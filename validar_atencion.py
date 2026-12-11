#!/usr/bin/env python3
"""Pruebas ligeras antes de tocar las GPUs para un entrenamiento largo."""

import argparse
from pathlib import Path
import torch
import yaml

from experimentos_atencion.geoattention import GeoAttention
from experimentos_atencion.physics_attention import PhysicsAttention


def test_blocks():
    torch.manual_seed(123)
    x = torch.randn(96, 8, requires_grad=True)
    features = torch.randn(96, 7)
    surf = torch.zeros(96, dtype=torch.bool)
    surf[:20] = True
    geo = GeoAttention(dim=8, heads=2, max_boundary=16, query_chunk=24)
    phys = PhysicsAttention(dim=8, heads=2, slices=8)
    for name, block in (('geo', geo), ('physics', phys)):
        if x.grad is not None:
            x.grad.zero_()
        output = block(x, features, surf) if name == 'geo' else block(x)
        assert tuple(output.shape) == (96, 8), tuple(output.shape)
        assert torch.isfinite(output).all(), name
        output.pow(2).mean().backward()
        assert x.grad is not None and torch.isfinite(x.grad).all(), name
        assert any(p.grad is not None and torch.isfinite(p.grad).all()
                   for p in block.parameters()), name
        print('[OK] %s: [96,8] + backward' % name, flush=True)


def test_fork():
    from torch_geometric.data import Data
    from torch_geometric.nn import radius_graph
    from models.MLP import MLP
    from experimentos_atencion.gunet_attention import GUNetAttention

    repo = Path(__file__).resolve().parent
    with (repo / 'params.yaml').open('r', encoding='utf-8') as handle:
        params = yaml.safe_load(handle)['GUNet']
    # 20x20, bajo 400 puntos; geometria local para radius_graph.
    side = torch.linspace(-0.2, 0.2, 20)
    xx, yy = torch.meshgrid(side, side)
    pos = torch.stack((xx.reshape(-1), yy.reshape(-1)), dim=1)
    n = pos.shape[0]
    features = torch.randn(n, 7)
    features[:, 0:2] = pos
    surf = torch.zeros(n, dtype=torch.bool)
    surf[:40] = True
    features[surf, 4] = 0
    features[surf, 5] = 0
    features[surf, 6] = 1
    edges = radius_graph(pos, r=params['r'], loop=True,
                         max_num_neighbors=int(params['max_neighbors']))
    data = Data(pos=pos, x=features, y=torch.randn(n, 4),
                surf=surf, edge_index=edges)
    for variant in ('geo', 'physics', 'both'):
        torch.manual_seed(100)
        encoder = MLP(params['encoder'], batch_norm=False)
        decoder = MLP(params['decoder'], batch_norm=False)
        network = GUNetAttention(params, encoder, decoder, variant=variant,
                                  max_boundary=32, query_chunk=128, slices=8)
        pred = network(data)
        assert pred.shape == data.y.shape, (variant, pred.shape)
        assert torch.isfinite(pred).all(), variant
        loss = (pred - data.y).square().mean()
        loss.backward()
        assert any(p.grad is not None and torch.isfinite(p.grad).all()
                   for p in network.parameters()), variant
        # Las ramas propias deben participar del backward.
        if variant in ('geo', 'both'):
            assert any(p.grad is not None for p in network.decoder.geo_fuse.parameters())
            assert any(p.grad is not None for p in network.decoder.geo.parameters())
        if variant in ('physics', 'both'):
            assert any(p.grad is not None for p in network.decoder.physics.parameters())
        num_params = sum(p.numel() for p in network.parameters() if p.requires_grad)
        print('[OK] GUNet + %-7s: %s, parametros=%s, backward=OK' %
              (variant, tuple(pred.shape), num_params), flush=True)
        del network


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--only-blocks', action='store_true',
                        help='Solo atenciones; no importa GUNet ni usa torch_geometric')
    args = parser.parse_args()
    print('torch = %s | CUDA disponible = %s' %
          (torch.__version__, torch.cuda.is_available()), flush=True)
    test_blocks()
    if not args.only_blocks:
        test_fork()
    print('VALIDACION COMPLETA: OK (CPU; ninguna epoca real)', flush=True)


if __name__ == '__main__':
    main()
