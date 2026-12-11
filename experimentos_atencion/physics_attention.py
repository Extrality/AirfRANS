"""Physics-Attention sobre estados fisicos agrupados (malla irregular).

Implementacion PyTorch sin dependencias nuevas de Slice -> Attention -> Deslice
segun Transolver (ICML 2024), https://arxiv.org/abs/2402.02366
Codigo original de referencia: https://github.com/thuml/Transolver/blob/main/Physics_Attention.py

Dimensiones y numero de slices mas pequenos que en modelos grandes de
Transolver: son elecciones de integracion para un bottleneck de solo 8 canales.
"""

import torch
from torch import nn


class PhysicsAttention(nn.Module):
    def __init__(self, dim=8, heads=2, head_dim=16, slices=32):
        super().__init__()
        if min(dim, heads, head_dim, slices) < 1:
            raise ValueError('Las dimensiones deben ser positivas')
        self.heads = heads
        self.head_dim = head_dim
        self.slices = slices
        self.scale = head_dim ** -0.5
        inner = heads * head_dim
        self.temperature = nn.Parameter(torch.ones(1, heads, 1, 1) * 0.5)
        self.in_x = nn.Linear(dim, inner)
        self.in_fx = nn.Linear(dim, inner)
        self.to_slice = nn.Linear(head_dim, slices)
        nn.init.orthogonal_(self.to_slice.weight)
        self.to_q = nn.Linear(head_dim, head_dim, bias=False)
        self.to_k = nn.Linear(head_dim, head_dim, bias=False)
        self.to_v = nn.Linear(head_dim, head_dim, bias=False)
        self.out = nn.Linear(inner, dim)

    def forward(self, z):
        if z.ndim != 2:
            raise ValueError('PhysicsAttention requiere [N,D] (un solo caso CFD)')
        n = z.shape[0]
        if n == 0:
            return z
        x_mid = self.in_x(z).reshape(n, self.heads, self.head_dim).permute(1, 0, 2)
        f_mid = self.in_fx(z).reshape(n, self.heads, self.head_dim).permute(1, 0, 2)
        # H,N,S. Por seguridad solo dividimos por temperaturas positivas.
        temp = self.temperature[0].clamp(min=0.1, max=5.0)
        weights = torch.softmax(self.to_slice(x_mid) / temp, dim=-1)
        weights_norm = weights.sum(dim=1).clamp_min(1e-5)  # H,S
        tokens = torch.einsum('hnd,hns->hsd', f_mid, weights) / weights_norm.unsqueeze(-1)
        q, k, v = self.to_q(tokens), self.to_k(tokens), self.to_v(tokens)
        a = torch.softmax(torch.matmul(q, k.transpose(-1, -2)) * self.scale, dim=-1)
        updated = torch.matmul(a, v)
        reconstructed = torch.einsum('hsd,hns->hnd', updated, weights)
        reconstructed = reconstructed.permute(1, 0, 2).contiguous().reshape(n, -1)
        return self.out(reconstructed)
