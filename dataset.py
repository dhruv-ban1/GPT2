import torch
import torch.nn as nn
from torch.utils.data import Dataset

class GPT2Dataset(Dataset):

    def __init__(self, device, ds, tokenizer, seq_len, stride : int = 2):

        super().__init__()
        self.device = device
        self.seq_len = seq_len
        if self.seq_len <= 0:
            raise ValueError("seq_len must be positive")
        
        self.stride = stride
        self.ds = ds
        self.tokenizer = tokenizer

        token_ids = []

        for text in ds:

            if not isinstance(text, str):
                continue

            if not text.strip():
                continue 
            
            tokens = tokenizer.encode(text)
            token_ids.extend(tokens)
            token_ids.append(tokenizer.eot_token)

        self.token_ids = torch.tensor(token_ids, dtype = torch.long)
        self.num_tokens = len(token_ids)
        self.num_samples = max(0 , (len(self.token_ids)- seq_len - 1)//self.stride + 1 )

    def __len__(self):
        return self.num_samples


    def __getitem__(self, idx):

        if idx < 0 or idx >= self.num_samples:
            raise IndexError("Dataset is out of range")


        start_index = idx * self.stride
        end_index = start_index + self.seq_len + 1

        chunk = self.token_ids[start_index : end_index]

        GPT_input = chunk[:-1]
        label = chunk[1:]

        return {
            "GPT_input": GPT_input,
            "label" : label
        }

        