import torch

# Tiny test tensors: more threads only add contention (16 threads measured ~140x slower).
torch.set_num_threads(min(4, torch.get_num_threads()))
