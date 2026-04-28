from pathlib import Path
import numpy as np
from torch.utils.data import Dataset
import torch
import glob


class NextTokenDataset(Dataset): 
    def __init__(self, token_ids, seq_len=64): 
        # We keep data as a numpy array (uses less memory than a Python list) 
        self.token_ids = token_ids
        self.seq_len = seq_len

    def __len__(self):
        # We can start a sequence anywhere except the very end 
        return len(self.token_ids) - self.seq_len - 1 

    def __getitem__(self, idx): 
        # Grab a window of data 
        # x: tokens at [idx ... idx+seq_len-1] 
        # y: tokens at [idx+1 ... idx+seq_len] (The "next" tokens) 
        x = self.token_ids[idx : idx + self.seq_len] 
        y = self.token_ids[idx + 1 : idx + self.seq_len + 1] 
        return torch.from_numpy(x.astype(np.int64)), torch.from_numpy(y.astype(np.int64)) 


def load_texts_from_glob(pattern):
    files = glob.glob(pattern)
    texts = []
    for f in sorted(files):
        p = Path(f)
        if p.exists():
            texts.append(p.read_text(encoding="utf-8"))
    return texts
