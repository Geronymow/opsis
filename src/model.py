"""The Opsis GPT, written from scratch. Read bottom-up: GPT -> Block -> Attention.

In the comments: B = texts in the batch, T = positions in the text, C = vector size.
"""

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class Config:
    vocab: int
    context: int = 128    # how many characters it can look back
    layers: int = 4
    heads: int = 6
    dim: int = 192        # size of the vector that represents each character
    dropout: float = 0.1


class Attention(nn.Module):
    """Each position chooses which earlier positions to pay attention to."""

    def __init__(self, cfg):
        super().__init__()
        self.heads = cfg.heads
        self.qkv = nn.Linear(cfg.dim, 3 * cfg.dim, bias=False)
        self.out = nn.Linear(cfg.dim, cfg.dim, bias=False)
        self.dropout = nn.Dropout(cfg.dropout)
        # Lower triangle: position t only sees 0 to t, never the future.
        mask = torch.tril(torch.ones(cfg.context, cfg.context, dtype=torch.bool))
        self.register_buffer("mask", mask, persistent=False)

    def forward(self, x):
        B, T, C = x.shape
        # q: what I look for. k: what I offer. v: what I hand over if chosen.
        q, k, v = self.qkv(x).split(C, dim=2)
        q, k, v = (t.view(B, T, self.heads, C // self.heads).transpose(1, 2) for t in (q, k, v))
        affinity = q @ k.transpose(-2, -1) / math.sqrt(k.size(-1))
        affinity = affinity.masked_fill(~self.mask[:T, :T], float("-inf"))
        weights = self.dropout(F.softmax(affinity, dim=-1))   # they add up to 1 per position
        y = (weights @ v).transpose(1, 2).reshape(B, T, C)
        return self.dropout(self.out(y))


class Block(nn.Module):
    """Attention (exchange information), then MLP (think about it)."""

    def __init__(self, cfg):
        super().__init__()
        self.norm1 = nn.LayerNorm(cfg.dim)
        self.attn = Attention(cfg)
        self.norm2 = nn.LayerNorm(cfg.dim)
        self.mlp = nn.Sequential(
            nn.Linear(cfg.dim, 4 * cfg.dim),
            nn.GELU(),
            nn.Linear(4 * cfg.dim, cfg.dim),
            nn.Dropout(cfg.dropout),
        )

    def forward(self, x):
        # The "x +" (residual connection) lets the gradient flow through the layers.
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class GPT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.token_emb = nn.Embedding(cfg.vocab, cfg.dim)
        self.pos_emb = nn.Embedding(cfg.context, cfg.dim)
        self.blocks = nn.Sequential(*[Block(cfg) for _ in range(cfg.layers)])
        self.norm = nn.LayerNorm(cfg.dim)
        self.head = nn.Linear(cfg.dim, cfg.vocab, bias=False)
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.zeros_(m.bias)

    def forward(self, ids, targets=None):
        x = self.token_emb(ids) + self.pos_emb(torch.arange(ids.size(1)))
        logits = self.head(self.norm(self.blocks(x)))   # a score for each character
        if targets is None:
            return logits, None
        # Loss: how surprised the model is by the character that actually came next.
        return logits, F.cross_entropy(logits.flatten(0, 1), targets.flatten())

    @torch.no_grad()
    def generate(self, ids, count, temperature=0.8):
        """Predicts one character, appends it to the text and repeats."""
        for _ in range(count):
            logits, _ = self(ids[:, -self.cfg.context :])
            probs = F.softmax(logits[:, -1] / temperature, dim=-1)
            ids = torch.cat([ids, torch.multinomial(probs, 1)], dim=1)
        return ids
