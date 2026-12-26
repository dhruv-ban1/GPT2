import math
import os
import torch
import numpy as np
import torch.nn as nn
from torch.nn import functional as F

from dataclasses import dataclass

import tiktoken
from torch.utils.data import DataLoader
from datasets import load_dataset

import time
from dataset import GPT2Dataset


from torch.distributed import init_process_group, destroy_process_group
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler

class CausalSelfAttention(nn.Module):

    def __init__(self, config):
        super().__init__()
        assert config.n_embd % config.n_head == 0

        # query, key and value matrices.
        self.c_attn = nn.Linear(config.n_embd , 3 * config.n_embd)

        # projection layer after attention calculation
        self.c_proj = nn.Linear(config.n_embd , config.n_embd)
        self.c_proj.NANOGPT_SCALE_INIT= 1
        # regularization
        self.n_head = config.n_head
        self.n_embd = config.n_embd
                             
        self.register_buffer("bias", torch.tril(torch.ones(config.block_size, config.block_size)).view(1, 1, config.block_size, config.block_size))


    def forward(self, x):
        B, T, C = x.size() # batch_size, sequence_length, embedding_dimension (d_model)

        qkv = self.c_attn(x)
        q, k, v = qkv.split(self.n_embd, dim=2)

        # forming query, key and value weight matrice with shape (Batch_size, n_heads, seq_len, head_dim)
        # (B, T, d_model) --> (B, nh, T , h_dim) where nh * h_dim = d_model
        q = q.view(B, T, self.n_head, C//self.n_head).transpose(1,2)
        k = k.view(B, T, self.n_head, C//self.n_head).transpose(1,2)
        v = v.view(B, T, self.n_head, C//self.n_head).transpose(1,2)

        # att = (q @ k.transpose(-2,-1)) * (1.0/math.sqrt(k.size(-1)))
        # att = att.masked_fill(self.bias[:,:,:T,:T] == 0, float('-inf'))
        # att = F.softmax(att, dim=-1)
        # y = att @ v

        y = F.scaled_dot_product_attention(q, k, v, is_causal= True)
        

        y = y.transpose(1,2).contiguous().view(B, T, C)

        y = self.c_proj(y)
        return y
      

class MLP(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4*config.n_embd)
        self.gelu = nn.GELU(approximate='tanh')
        self.c_proj = nn.Linear(4*config.n_embd , config.n_embd)
        self.c_proj.NANOGPT_SCALE_INIT = 1

    def forward(self, x):
        x = self.c_fc(x)
        x = self.gelu(x)
        x = self.c_proj(x)

        return x 


class Block(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd)
        self.mlp = MLP(config)

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))

        return x 
    

@dataclass
class GPT2Config:
    block_size: int = 256
    batch_size: int = 8
    seq_len: int = 128
    vocab_size: int = 50304 # (In 50257 their are 50000 BPE tokens + 256 bytes tokens + 1 < |endoftext| > token)
    n_layers: int = 6
    n_head: int = 8
    n_embd: int = 512
    num_epoch: int = 10


class GPT2(nn.Module):

    def __init__(self, config):
        super().__init__()

        self.config = config

        self.transformer = nn.ModuleDict(dict(
            wte = nn.Embedding(config.vocab_size, config.n_embd),
            wpe = nn.Embedding(config.block_size, config.n_embd),
            h = nn.ModuleList([Block(config) for _ in range(config.n_layers)]),
            ln_f = nn.LayerNorm(config.n_embd)
        ))

        self.lm_head = nn.Linear(config.n_embd, config.vocab_size , bias = False)

        # same weight matrix is shared between the token embeddings layer and output projection layer
        # weight sharing
        self.transformer.wte.weight = self.lm_head.weight

        #init params 
        self.apply(self._init_weights)


    def _init_weights(self, module):
        if isinstance(module , nn.Linear):
            std = 0.02
            if hasattr(module, 'NANOGPT_SCALE_INIT'):
                std *= (2 * self.config.n_layers) ** -0.5
            torch.nn.init.normal_(module.weight, mean= 0.0 , std = std)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean= 0.0, std = 0.02)


    def forward(self, idx, targets=None):

        # idx is of shape (B , T)
        B, T = idx.size() 

        assert T <= self.config.block_size, f"Cannot forward teh sequence of length {T}, max context length is {self.config.block_size}"

        #forward the token and position embeddings 
        pos = torch.arange(0, T, dtype = torch.long, device = idx.device)
        pos_emb = self.transformer.wpe(pos)
        tok_emb = self.transformer.wte(idx)
        x = tok_emb + pos_emb

        # passing the inputs from  the transformers blocks 
        for block in self.transformer.h:
            x = block(x)

        # passing through the last layernorm and the classifier
        x = self.transformer.ln_f(x)

        # Projection the outputs to vocabsize
        logits = self.lm_head(x) # (B, T , Vocab_size)
        loss = None
        if targets is not None:
            # we are flattening out the input tensor because cross_entropy don't work on multidimensional tensor so making 
            # (B, T , vocab_size) -> (B * T  , vocab_size)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss



# num_return_sequences = 5
# max_length = 30

# ########################################
# ## TRAINING PIPELINE
# ########################################

# ddp = int(os.environ.get('RANK', -1)) != -1

# if ddp:
#     assert torch.cuda.is_available(), "CUDA is required for distributed training"
#     init_process_group(backend="nccl")
#     ddp_rank = int(os.environ['RANK'])
#     ddp_local_rank = int(os.environ['LOCAL_RANK'])
#     ddp_world_size = int(os.environ['WORLD_SIZE'])
#     device= f'cuda:{ddp_local_rank}'
#     torch.cuda.set_device(device)
#     master_process = ddp_rank == 0

# else:
#     ddp_rank = 0
#     ddp_local_rank = 0
#     ddp_world_size = 1
#     master_process = True

#     device = "cpu"
#     if torch.cuda.is_available():
#         device = "cuda"
#     elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
#         device = "mps"
#     print(f"Using device: {device}")


# # device = "cpu"
# # if torch.cuda.is_available():
# #     device = "cuda"

# # print(f"Using device: {device}")

# torch.manual_seed(1337)
# if torch.cuda.is_available():
#     torch.cuda.manual_seed(1337)

# total_batch_size = 524288
# B = 8
# T = 128

# assert total_batch_size % (B * T * ddp_world_size) == 0, "make sure the total batch size is divisible by the product of B and T"
# grad_accumulation_steps = total_batch_size // (B * T * ddp_world_size)

# if master_process:
#     print(f"Running with gradient accumulation steps: {grad_accumulation_steps}")

# ## Training Pipeline
# tokenizer = tiktoken.get_encoding('gpt2')
# d = load_dataset("text", data_files={"train": "data/tinyshakespeare/input.txt"})["train"]

# d = d["text"][:10000]

# train_dataset = GPT2Dataset(device, d, tokenizer, 128, 2)

# if ddp:
#     train_sampler = DistributedSampler(
#         train_dataset,
#         num_replicas=ddp_world_size,
#         rank=ddp_rank,
#         shuffle=True,
#         drop_last=True
#     )
# else:
#     train_sampler = None

# train_dataloader = DataLoader(
#     train_dataset,
#     batch_size=B,
#     sampler=train_sampler,
#     shuffle=(train_sampler is None),
#     drop_last=True,
#     num_workers=0,
#     pin_memory=(device.startswith("cuda"))
# )

# # train_dataloader = DataLoader(
# #     train_dataset,
# #     batch_size = 8,
# #     shuffle= True,
# #     drop_last = True
# # )

# # batch = next(iter(train_dataloader))

# # GPT_input = batch["GPT_input"]
# # label = batch["label"]

# # print(GPT_input.shape)
# # print(label.shape)

# # # tokens = tokenizer.encode("Hello, I am a language Model")
# # # tokens = torch.tensor(tokens ,dtype = torch.long)
# # # tokens = tokens.unsqueeze(0).repeat(num_return_sequences, 1)
# # # x = tokens.to(device)

# # x = GPT_input
# # y = label
# torch.set_float32_matmul_precision('high')
 
# model = GPT2(GPT2Config())
# model.to(device)
# # model = torch.compile(model)

# if ddp:
#     model = DDP(model, device_ids=[ddp_local_rank], output_device=ddp_local_rank)

# max_lr = 3e-4
# min_lr = max_lr * 0.1
# warmup_steps = 10
# max_steps = 50

# def get_lr(it):

#     if it < warmup_steps:
#         return max_lr * (it +1)/warmup_steps

#     if it > max_steps:
#         return min_lr

#     decay_ratio= (it-warmup_steps)/(max_steps - warmup_steps)
#     assert 0 <= decay_ratio <= 1
#     coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
#     return min_lr + coeff * (max_lr - min_lr)


# optimizer = torch.optim.AdamW(model.parameters() , lr= 3e-4, betas=(0.9, 0.95), eps=1e-8)
# batch_iter = iter(train_dataloader)

# for i in range(50):
#     t0 = time.time()
#     optimizer.zero_grad()
#     loss_accumulated = 0.0
#     for micro_step in range(grad_accumulation_steps):
#         batch = next(batch_iter)
#         x = batch["GPT_input"].to(device)
#         y = batch["label"].to(device)
#         with torch.autocast(device_type=device, dtype= torch.bfloat16):
#             _, loss = model(x , y)
#         loss = loss / grad_accumulation_steps
#         loss_accumulated += loss.detach()
#         if ddp:
#             model.require_backward_grad_sync = (micro_step == grad_accumulation_steps - 1)
#         loss.backward()

#     if ddp:
#         torch.dist.all_reduce(loss_accumulated, op=torch.dist.ReduceOp.AVG)
#     norm= torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
#     lr = get_lr(i)
#     for param_group in optimizer.param_groups:
#         param_group['lr'] = lr

#     optimizer.step()
#     # this line helps in completing the queued process on GPU
#     torch.cuda.synchronize()

#     t1 = time.time()
#     dt = (t1 - t0) * 1000
#     token_processed = (train_dataloader.batch_size * train_dataloader.dataset.seq_len * grad_accumulation_steps * ddp_world_size)
#     token_per_sec = token_processed/(t1-t0)

#     if master_process:
#         print(f"step {i} | loss: {loss_accumulated.item() : .6f} | lr: {lr : .4e} | norm: {norm: .4f} | dt: {dt : .2f}ms | tok/sec: {token_per_sec: .2f}")

# if ddp:
#     destroy_process_group()
# # logits , loss = model(x, label)

# # print(loss)

# import sys ; sys.exit(0)

# torch.manual_seed(42)
# torch.cuda.manual_seed(42)

# while x.size(1) < max_length :
#     with torch.no_grad():

#         logits, loss = model(x)
#         logits = logits[: ,-1, :] # (B , T , vocab_size) -> (B, vocab_size) as we only want the last token's projection in each sentences in a batch

#         probs = torch.softmax(logits, dim= -1)

#         topk_probs, topk_indices = torch.topk(probs, 50, dim =-1)

#         ix = torch.multinomial(topk_probs, 1)
#         xcol = torch.gather(topk_indices , -1 , ix)
#         x = torch.cat((x ,xcol), dim = -1)




# #Testing that whole setup is working (untrained model)
# for i in range(num_return_sequences):
#     tokens = x[i, :max_length].tolist()
#     decoded = tokenizer.decode(tokens)
#     print("> ", decoded)




