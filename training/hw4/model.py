"""Small adaptation of gMLP (Liu et al., NeurIPS 2021) to five audio tokens.
Each token contains 168 statistics: one global token and four ordered segments.
This is not a reproduction of the paper's vision/language experiments.
"""
import torch
from torch import nn

class SpatialGate(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.mix = nn.Linear(5, 5)
        nn.init.normal_(self.mix.weight, std=0.01)
        nn.init.ones_(self.mix.bias)

    def forward(self, x):
        u, v = x.chunk(2, dim=-1)
        return u * self.mix(self.norm(v).transpose(1, 2)).transpose(1, 2)

class Block(nn.Module):
    def __init__(self, width, dropout):
        super().__init__()
        self.layers = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width * 4),
            nn.GELU(), SpatialGate(width * 2), nn.Linear(width * 2, width), nn.Dropout(dropout))

    def forward(self, x):
        return x + self.layers(x)

class AudioGMLP(nn.Module):
    def __init__(self, width=64, depth=2, dropout=0.25):
        super().__init__()
        self.project = nn.Linear(168, width)
        self.blocks = nn.Sequential(*(Block(width, dropout) for _ in range(depth)))
        self.norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, 10)

    def forward(self, x):
        x = self.project(x.reshape(-1, 5, 168))
        return self.head(self.norm(self.blocks(x)).mean(1))
