"""O GPTeco, escrito do zero. Leia de baixo para cima: GPT -> Bloco -> Atencao.

Nos comentários: B = textos no lote, T = posições no texto, C = tamanho do vetor.
"""

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class Config:
    vocab: int
    contexto: int = 128   # quantos caracteres ele enxerga para trás
    camadas: int = 4
    cabecas: int = 6
    dim: int = 192        # tamanho do vetor que representa cada caractere
    dropout: float = 0.1


class Atencao(nn.Module):
    """Cada posição escolhe em quais posições anteriores prestar atenção."""

    def __init__(self, cfg):
        super().__init__()
        self.cabecas = cfg.cabecas
        self.qkv = nn.Linear(cfg.dim, 3 * cfg.dim, bias=False)
        self.saida = nn.Linear(cfg.dim, cfg.dim, bias=False)
        self.dropout = nn.Dropout(cfg.dropout)
        # Triângulo inferior: a posição t só enxerga de 0 até t, nunca o futuro.
        mascara = torch.tril(torch.ones(cfg.contexto, cfg.contexto, dtype=torch.bool))
        self.register_buffer("mascara", mascara, persistent=False)

    def forward(self, x):
        B, T, C = x.shape
        # q: o que procuro. k: o que ofereço. v: o que entrego se me escolherem.
        q, k, v = self.qkv(x).split(C, dim=2)
        q, k, v = (t.view(B, T, self.cabecas, C // self.cabecas).transpose(1, 2) for t in (q, k, v))
        afinidade = q @ k.transpose(-2, -1) / math.sqrt(k.size(-1))
        afinidade = afinidade.masked_fill(~self.mascara[:T, :T], float("-inf"))
        pesos = self.dropout(F.softmax(afinidade, dim=-1))   # somam 1 por posição
        y = (pesos @ v).transpose(1, 2).reshape(B, T, C)
        return self.dropout(self.saida(y))


class Bloco(nn.Module):
    """Atenção (trocar informação) e depois MLP (pensar sobre ela)."""

    def __init__(self, cfg):
        super().__init__()
        self.norma1 = nn.LayerNorm(cfg.dim)
        self.atencao = Atencao(cfg)
        self.norma2 = nn.LayerNorm(cfg.dim)
        self.mlp = nn.Sequential(
            nn.Linear(cfg.dim, 4 * cfg.dim),
            nn.GELU(),
            nn.Linear(4 * cfg.dim, cfg.dim),
            nn.Dropout(cfg.dropout),
        )

    def forward(self, x):
        # O "x +" (conexão residual) deixa o gradiente atravessar as camadas.
        x = x + self.atencao(self.norma1(x))
        return x + self.mlp(self.norma2(x))


class GPT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.emb_token = nn.Embedding(cfg.vocab, cfg.dim)
        self.emb_posicao = nn.Embedding(cfg.contexto, cfg.dim)
        self.blocos = nn.Sequential(*[Bloco(cfg) for _ in range(cfg.camadas)])
        self.norma = nn.LayerNorm(cfg.dim)
        self.cabeca = nn.Linear(cfg.dim, cfg.vocab, bias=False)
        self.apply(self._iniciar)

    @staticmethod
    def _iniciar(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.zeros_(m.bias)

    def forward(self, ids, alvos=None):
        x = self.emb_token(ids) + self.emb_posicao(torch.arange(ids.size(1)))
        logits = self.cabeca(self.norma(self.blocos(x)))   # nota de cada caractere
        if alvos is None:
            return logits, None
        # Loss: a surpresa do modelo ao ver o caractere que veio de verdade.
        return logits, F.cross_entropy(logits.flatten(0, 1), alvos.flatten())

    @torch.no_grad()
    def gerar(self, ids, quantos, temperatura=0.8):
        """Prevê um caractere, junta ao texto e repete."""
        for _ in range(quantos):
            logits, _ = self(ids[:, -self.cfg.contexto :])
            probs = F.softmax(logits[:, -1] / temperatura, dim=-1)
            ids = torch.cat([ids, torch.multinomial(probs, 1)], dim=1)
        return ids
