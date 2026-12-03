"""Study notes: minimal sketches of the core transformer blocks.

Not imported anywhere. These are the bare forward passes of the blocks that
`miniserve/engine/model.py` implements in full (constructors, weights, fp32 RMSNorm
numerics, GQA attention over the paged KV cache).
"""

import torch
import torch.nn.functional as F
from torch import nn

class RMSNorm(nn.Module):
    def forward(self, x):
        return self.w * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)

class SwiGLU(nn.Module):
    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))

class DecoderLayer(nn.Module):
    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x
