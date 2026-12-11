"""GeoAttention: atencion consulta(superficie) inspirada en GeoANF.

Referencia: Learning Airfoil Flow Field Representation via Geometric Attention
Neural Field (Applied Sciences 2024), https://doi.org/10.3390/app142210685

Es una adaptacion del MECANISMO al estado latente de GUNet, NO una copia de
la arquitectura completa GeoANF. No utiliza GAT local.
"""

import math
import torch
from torch import nn


class GeoAttention(nn.Module):
    """Consultas latentes [N, dim] atienden a nodos de pared [M, 7].

    Para controlar memoria, divide consultas en bloques y, si M excede
    max_boundary, usa una seleccion determinista uniforme de indices. Es una
    adaptacion de ingenieria; GeoANF original utiliza la nube de frontera.
    """

    def __init__(self, dim=8, boundary_features=7, heads=2, head_dim=16,
                 max_boundary=256, query_chunk=512):
        super().__init__()
        if min(dim, boundary_features, heads, head_dim, max_boundary, query_chunk) < 1:
            raise ValueError('Las dimensiones y los limites deben ser positivos')
        self.heads = heads
        self.head_dim = head_dim
        self.max_boundary = max_boundary
        self.query_chunk = query_chunk
        self.scale = head_dim ** -0.5
        inner = heads * head_dim
        self.query = nn.Linear(dim, inner, bias=False)
        self.boundary_encoder = nn.Sequential(
            nn.Linear(boundary_features, inner), nn.ReLU(),
            nn.Linear(inner, inner), nn.ReLU(),
            nn.Linear(inner, inner),
        )
        self.key = nn.Linear(inner, inner, bias=False)
        self.value = nn.Linear(inner, inner, bias=False)
        self.output = nn.Linear(inner, dim)

    def forward(self, z, features, surf):
        if z.ndim != 2 or features.ndim != 2 or surf.ndim != 1:
            raise ValueError('Se requieren z[N,D], features[N,7] y surf[N]')
        if features.shape[0] != z.shape[0] or surf.numel() != z.shape[0]:
            raise ValueError('Numero de nodos inconsistente en GeoAttention')
        if z.shape[0] == 0:
            return z
        surface_ids = torch.nonzero(surf.bool(), as_tuple=False).flatten()
        if surface_ids.numel() == 0:
            # No inducir una representacion ficticia de la superficie.
            return torch.zeros_like(z)
        if surface_ids.numel() > self.max_boundary:
            choose = torch.linspace(0, surface_ids.numel()-1,
                                    steps=self.max_boundary, device=z.device).long()
            surface_ids = surface_ids[choose]
        b = self.boundary_encoder(features[surface_ids])
        m = b.shape[0]
        k = self.key(b).reshape(m, self.heads, self.head_dim).permute(1, 0, 2)
        v = self.value(b).reshape(m, self.heads, self.head_dim).permute(1, 0, 2)
        chunks = []
        for start in range(0, z.shape[0], self.query_chunk):
            part = z[start:start + self.query_chunk]
            q = self.query(part).reshape(part.shape[0], self.heads, self.head_dim)
            q = q.permute(1, 0, 2)
            a = torch.softmax(torch.matmul(q, k.transpose(-1, -2)) * self.scale, dim=-1)
            context = torch.matmul(a, v).permute(1, 0, 2).contiguous()
            context = context.reshape(part.shape[0], self.heads * self.head_dim)
            chunks.append(self.output(context))
        return torch.cat(chunks, dim=0)
