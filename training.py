########################################
## TRAINING PIPELINE
########################################
import math
import os
import torch
import numpy as np
import torch.nn as nn
from torch.nn import functional as F

from dataclasses import dataclass

import tiktoken
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
from datasets import load_dataset
import time


from torch.distributed import init_process_group, destroy_process_group
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler

from gpt2_DDP import GPT2, GPT2Config
from config import get_config
from dataset import GPT2Dataset



def get_tokenizer():
    tokenizer = tiktoken.get_encoding('gpt2') 
    return tokenizer


def get_dataset(device, config, ddp, ddp_world_size, ddp_rank):
    d = load_dataset("text", data_files={"train": "data/tinyshakespeare/input.txt"})["train"]
    d = d["text"][:10000]

    tokenizer = get_tokenizer()
    train_dataset = GPT2Dataset(device, d, tokenizer, config["seq_len"], config["stride"])

    if ddp:
        train_sampler = DistributedSampler(
            train_dataset,
            num_replicas=ddp_world_size,
            rank=ddp_rank,
            shuffle=True,
            drop_last=True
        )
    else:
        train_sampler = None

    train_dataloader = DataLoader(
        train_dataset,
        batch_size=config["batch_size"],
        sampler=train_sampler,
        shuffle=(train_sampler is None),
        drop_last=True,
        num_workers=0,
        pin_memory=(device.startswith("cuda"))
    )

    return train_dataloader, train_sampler


def get_model(device, config, ddp, ddp_local_rank):
    model = GPT2(config)
    model.to(device)
    # model = torch.compile(model)
    if ddp:
        model = DDP(model, device_ids=[ddp_local_rank], output_device=ddp_local_rank)
    return model


max_lr = 3e-4
min_lr = max_lr * 0.1
warmup_steps = 10
max_steps = 50

def get_lr(it, max_lr = 3e-4, min_lr = max_lr * 0.1, warmup_steps = 10, max_steps = 50):

    if it < warmup_steps:
        return max_lr * (it +1)/warmup_steps

    if it > max_steps:
        return min_lr

    decay_ratio= (it-warmup_steps)/(max_steps - warmup_steps)
    assert 0 <= decay_ratio <= 1
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (max_lr - min_lr)



def train_model(model_config, config):
    ddp = int(os.environ.get('RANK', -1)) != -1

    if ddp:
        assert torch.cuda.is_available(), "CUDA is required for distributed training"
        init_process_group(backend="nccl")
        ddp_rank = int(os.environ['RANK'])
        ddp_local_rank = int(os.environ['LOCAL_RANK'])
        ddp_world_size = int(os.environ['WORLD_SIZE'])
        device= f'cuda:{ddp_local_rank}'
        torch.cuda.set_device(device)
        master_process = ddp_rank == 0

    else:
        ddp_rank = 0
        ddp_local_rank = 0
        ddp_world_size = 1
        master_process = True

        device = "cpu"
        if torch.cuda.is_available():
            device = "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = "mps"
        print(f"Using device: {device}")

    torch.manual_seed(1337)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(1337)

    total_batch_size = 4 * (config["batch_size"] * config["seq_len"])
    B = config["batch_size"]
    T = config["seq_len"]

    assert total_batch_size % (B * T * ddp_world_size) == 0, "make sure the total batch size is divisible by the product of B and T"
    grad_accumulation_steps = total_batch_size // (B * T * ddp_world_size)

    if master_process:
        print(f"Running with gradient accumulation steps: {grad_accumulation_steps}")


    train_dataloader, train_sampler = get_dataset(device, config, ddp, ddp_world_size, ddp_rank)
    model = get_model(device, model_config, ddp, ddp_local_rank)

    num_optimizer_steps = len(train_dataloader)// grad_accumulation_steps

    if num_optimizer_steps ==0:
        raise ValueError("Not Enough batcehs for one gradient accumalation step")

    # optimizer = torch.optim.Adam(model.parameters(), lr=config['lr'], eps=1e-9)
    # scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    max_steps = num_optimizer_steps * config["num_epochs"]

    if master_process:
        print(f"Gradient accumalation: {grad_accumulation_steps}")
        print(f"Optimizer steps per epoch: {num_optimizer_steps}")
        print(f"Total Optimizer steps: {max_steps}")

    
    optimizer = torch.optim.AdamW(model.parameters() , lr= config["lr"], betas=(0.9, 0.95), eps=1e-8)

    initial_epoch = 0
    global_step = 0
    writer =None
    if master_process:
        writer = SummaryWriter(config["experiment_name"])
    # batch_iter = iter(train_dataloader)
    for epoch in range(initial_epoch , config['num_epochs']):

        if ddp:
            train_sampler.set_epoch(epoch)

        model.train()
        
        batch_iterator = tqdm(range(num_optimizer_steps), desc=f"Training Epoch {epoch +1}/{config["num_epochs"]}", disable = not master_process)

        train_iter = iter(train_dataloader)

        for batch_index in batch_iterator:
            t0 = time.time()
            optimizer.zero_grad()
            loss_accumulated = 0.0
            for micro_step in range(grad_accumulation_steps):
                batch = next(train_iter)
                x = batch["GPT_input"].to(device)
                y = batch["label"].to(device)
                with torch.autocast(device_type=device, dtype= torch.bfloat16):
                    _, loss = model(x , y)
                loss = loss / grad_accumulation_steps
                loss_accumulated += loss.detach()
                if ddp:
                    model.require_backward_grad_sync = (micro_step == grad_accumulation_steps - 1)
                loss.backward()

            if ddp:
                torch.dist.all_reduce(loss_accumulated, op=torch.dist.ReduceOp.AVG)

            

            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            # lr = get_lr(batch_index)
            lr = get_lr(
                global_step,
                max_lr=config["lr"],
                min_lr=config["min_learning_rate"],
                warmup_steps=config["warmup_steps"],
                max_steps=max_steps
            )

            for param_group in optimizer.param_groups:
                param_group['lr'] = lr

            # Updating the weights
            optimizer.step()

            # this line helps in completing the queued process on GPU
            if device.startswith('cuda'):
                torch.cuda.synchronize()    

            t1 = time.time()
            dt = (t1 - t0) * 1000
            # token_processed = (train_dataloader.batch_size * train_dataloader.dataset.seq_len * grad_accumulation_steps * ddp_world_size)
            # token_per_sec = token_processed/(t1-t0)
            if master_process:

                batch_iterator.set_postfix({
                    "loss": f"{loss_accumulated.item():.4f}",
                    "lr": f"{lr:.2e}",
                    "norm": f"{norm.item():.3f}",
                    "time": f"{dt:.1f}ms"
                })

                writer.add_scalar(
                    "train_loss",
                    loss_accumulated.item(),
                    global_step
                )

                writer.add_scalar(
                    "learning_rate",
                    lr,
                    global_step
                )

            global_step+= 1
        

            # if master_process:
            #     print(f"step {batch_index} | loss: {loss_accumulated.item() : .6f} | lr: {lr : .4e} | norm: {norm: .4f} | dt: {dt : .2f}ms | tok/sec: {token_per_sec: .2f}")
    
    if master_process:
        print("Training Process is Completed")

    if writer is not None:
        writer.close()

    if ddp:
        destroy_process_group()


if __name__ == "__main__":
    # warnings.filterwarnings('ignore')
    model_config = GPT2Config()
    config = get_config()
    train_model(model_config, config)
