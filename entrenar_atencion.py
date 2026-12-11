#!/usr/bin/env python3
"""Entrena la variante GUNet-Attention sin tocar main.py/params.yaml.

Ejemplos:
 python entrenar_atencion.py --variant geo --task full --epochs 5 --pilot
 python entrenar_atencion.py --variant geo --task full --checkpoint-every 5
 python entrenar_atencion.py --variant geo --task full --resume
"""

import argparse
import copy
import inspect
import json
import os
from pathlib import Path
import random

import numpy as np
import torch
import yaml

from dataset import Dataset
import train
from models.MLP import MLP
from experimentos_atencion.gunet_attention import GUNetAttention, VARIANT_NAMES


def cli():
    p = argparse.ArgumentParser(description='AirfRANS GUNet + GeoANF/Transolver')
    p.add_argument('--variant', choices=list(VARIANT_NAMES), required=True)
    p.add_argument('--task', choices=('full', 'scarce', 'reynolds', 'aoa'), default='full')
    p.add_argument('--epochs', type=int, default=None,
                   help='Default: 398 desde params.yaml; cambiar solo para piloto')
    p.add_argument('--pilot', action='store_true', help='Aisla salidas de una prueba corta')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--checkpoint-every', type=int, default=5)
    p.add_argument('--gpu', type=int, default=None,
                   help='GPU logica visible. Si CUDA_VISIBLE_DEVICES=0, usar 0')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--max-boundary', type=int, default=256)
    p.add_argument('--query-chunk', type=int, default=512)
    p.add_argument('--slices', type=int, default=32)
    p.add_argument('--init-from-gunet', action='store_true',
                   help='Warm start desde GUNet original (NO comparable con from-scratch)')
    args = p.parse_args()
    if args.checkpoint_every < 1 or (args.epochs is not None and args.epochs < 1):
        p.error('epochs y checkpoint-every deben ser >= 1')
    if args.resume and args.init_from_gunet:
        p.error('No combinar --resume y --init-from-gunet')
    if args.pilot and args.epochs is None:
        p.error('--pilot requiere --epochs N (ej. 5)')
    if args.epochs is not None and not args.pilot and args.epochs != 398:
        p.error('Usa --pilot para ejecuciones con menos de 398 epocas')
    if args.init_from_gunet and not args.pilot:
        p.error('Warm start por ahora solo esta habilitado para pilotos; '
                'el experimento final debe ser from-scratch')
    return args


def main():
    args = cli()
    repo = Path(__file__).resolve().parent
    if Path.cwd().resolve() != repo:
        raise SystemExit('Primero entra a codigo/AirfRANS y ejecuta ahi este archivo')
    if not (repo / 'Dataset/manifest.json').is_file():
        raise FileNotFoundError('Falta Dataset/manifest.json o su enlace al dataset')
    if 'checkpoint_dir' not in inspect.signature(train.main).parameters:
        raise RuntimeError('Tu train.py no contiene el parche de checkpoints existente; '
                           'no se iniciara entrenamiento sin proteccion de pesos')

    with (repo / 'params.yaml').open('r', encoding='utf-8') as stream:
        hparams = copy.deepcopy(yaml.safe_load(stream)['GUNet'])
    if args.epochs is not None:
        hparams['nb_epochs'] = args.epochs
    if hparams['batch_size'] != 1:
        raise RuntimeError('Solo batch_size=1; el articulo usa batch_size=1')

    name = VARIANT_NAMES[args.variant]
    if args.pilot:
        name += 'Pilot'
    if args.init_from_gunet:
        name += 'Warm'
    checkpoint_dir = repo.parent.parent / 'checkpoints' / name / args.task / 'run_01'
    log_path = repo / 'metrics' / args.task / name
    if not args.resume and (checkpoint_dir / 'checkpoint_latest.pt').exists():
        raise FileExistsError('Checkpoint ya existente: %s; utiliza --resume' % checkpoint_dir)
    if args.resume and not (checkpoint_dir / 'checkpoint_latest.pt').exists():
        raise FileNotFoundError('No hay checkpoint para reanudar: ' + str(checkpoint_dir))
    if args.resume and not args.pilot and args.epochs is not None:
        raise RuntimeError('Para reanudar entrenamiento completo omite --epochs')

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    if args.gpu is not None:
        if not torch.cuda.is_available():
            raise RuntimeError('Se pidio GPU pero CUDA no esta disponible')
        if args.gpu >= torch.cuda.device_count() or args.gpu < 0:
            raise RuntimeError('Indice de GPU logica no visible')
    device = ('cuda:%d' % (args.gpu or 0)) if torch.cuda.is_available() else 'cpu'
    print('[ATENCION] Modelo:', name, '| Tarea:', args.task, '| Dispositivo:', device,
          '| Epocas:', hparams['nb_epochs'], flush=True)
    print('[ATENCION] Ruta checkpoints:', checkpoint_dir, flush=True)
    print('[ATENCION] Ruta metricas:', log_path, flush=True)

    with (repo / 'Dataset/manifest.json').open('r', encoding='utf-8') as stream:
        manifest = json.load(stream)
    names = manifest[args.task + '_train']
    n_val = int(0.1 * len(names))
    training, validation = names[:-n_val], names[-n_val:]
    train_dataset, coef_norm = Dataset(training, norm=True, sample=None)
    val_dataset = Dataset(validation, sample=None, coef_norm=coef_norm)

    encoder = MLP(hparams['encoder'], batch_norm=False)
    decoder = MLP(hparams['decoder'], batch_norm=False)
    model = GUNetAttention(hparams, encoder, decoder, variant=args.variant,
                           max_boundary=args.max_boundary,
                           query_chunk=args.query_chunk, slices=args.slices)
    if args.init_from_gunet:
        original_ckpt = (repo.parent.parent / 'checkpoints/GUNet/full/run_01/checkpoint_latest.pt')
        if not original_ckpt.is_file():
            raise FileNotFoundError('No existe el checkpoint original: ' + str(original_ckpt))
        saved = torch.load(str(original_ckpt), map_location='cpu')
        if 'model_state_dict' not in saved:
            raise RuntimeError('Checkpoint original no contiene model_state_dict')
        transferred, fresh = model.load_original_gunet_weights(saved['model_state_dict'])
        print('[ATENCION] Warm start desde GUNet: %d tensores; %d nuevos.' % (transferred, fresh))

    trained = train.main(device, train_dataset, val_dataset, model, hparams,
                         str(log_path), criterion='MSE_weighted', val_iter=10,
                         reg=1.0, name_mod=name, val_sample=True,
                         checkpoint_dir=str(checkpoint_dir), resume=args.resume,
                         checkpoint_every=args.checkpoint_every)
    # train.main ya almacena metrics/<task>/<name>/model y todas las graficas.
    print('[ATENCION] Entrenamiento finalizado:', name, flush=True)


if __name__ == '__main__':
    main()
