#!/usr/bin/env python3
"""Benchmark sincronizado del forward de AirfRANS. No entrena ni modifica score.json."""
import csv
import gc
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch_geometric.nn import radius_graph
from dataset import Dataset
from evaluar_airfrans import rutas, leer_estado, preparar_modelo

MODELOS = ('GUNet', 'GUNetGeo', 'GUNetPhysics', 'GUNetGeoPhysics')
SEED, N_CASOS, WARMUP, REP = 1729, 10, 5, 20
NODOS = 32000

def main():
    repo, root, data_dir = rutas()
    if Path.cwd().resolve() != repo:
        raise SystemExit('Ejecutar desde codigo/AirfRANS')
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise SystemExit('Selecciona una sola GPU con CUDA_VISIBLE_DEVICES')
    device = torch.device('cuda:0')
    base = root / 'resultados/evaluacion_airfrans/full'
    out = base / 'RESULTADOS_DEFINITIVOS'
    origen = out / 'TABLA_CONSOLIDADA_FINAL_4_MODELOS.csv'
    destino = out / 'TABLA_CONSOLIDADA_FINAL_4_MODELOS_CON_INFERENCIA.csv'
    registro = out / 'BENCHMARK_INFERENCIA.json'
    if destino.exists() or registro.exists():
        raise SystemExit('Ya existen resultados del benchmark. Conserva o renombra esos archivos antes de repetir.')
    with origen.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        columnas = list(reader.fieldnames)
        filas = list(reader)
    assert len(filas) == 4 and {f['Modelo'] for f in filas} == set(MODELOS)

    manifest = json.loads((data_dir / 'manifest.json').read_text())
    train, test = manifest['full_train'], manifest['full_test']
    assert len(train) == 800 and len(test) == 200
    casos = random.Random(SEED).sample(test, N_CASOS)
    configuraciones = {}
    for nombre in MODELOS:
        done = json.loads((base / nombre / 'DONE.json').read_text())
        assert done['epoch_completed'] == 398 and done['n_test_total'] == 200
        hp = done['training_hparams']
        assert int(hp['subsampling']) == NODOS and int(hp['batch_size']) == 1
        ckpt, ruta, estado = leer_estado(nombre, repo, root)
        if estado != 'OK':
            raise RuntimeError(nombre + ': ' + estado)
        net = preparar_modelo(nombre, hp, ckpt)
        npar = sum(p.numel() for p in net.parameters())
        assert npar == int(next(f['Parametros'] for f in filas if f['Modelo'] == nombre))
        configuraciones[nombre] = hp
        del net, ckpt
    hp0 = configuraciones['GUNet']
    for hp in configuraciones.values():
        assert hp['r'] == hp0['r'] and hp['max_neighbors'] == hp0['max_neighbors']
    print('[GPU]', torch.cuda.get_device_name(device), flush=True)
    print('[NORMALIZACION] Reutilizando el procedimiento de train: 720 simulaciones CPU.', flush=True)
    entrenamiento, coef_norm = Dataset(train[:-80], norm=True, sample=None)
    del entrenamiento
    gc.collect()

    # Las mismas diez entradas, con los mismos nodos, para cada arquitectura.
    entradas = []
    rng = random.Random(SEED)
    for caso in casos:
        data = Dataset([caso], sample=None, coef_norm=coef_norm)[0]
        idx = torch.tensor(rng.sample(range(data.x.size(0)), NODOS), dtype=torch.long)
        for campo in ('pos', 'x', 'y', 'surf'):
            setattr(data, campo, getattr(data, campo)[idx])
        data.batch = torch.zeros(NODOS, dtype=torch.long)
        data.edge_index = None
        entradas.append(data)
        print('[ENTRADA]', caso, flush=True)

    resultados = {}
    for nombre in MODELOS:
        hp = configuraciones[nombre]
        ckpt, _, estado = leer_estado(nombre, repo, root)
        if estado != 'OK':
            raise RuntimeError(nombre + ': ' + estado)
        net = preparar_modelo(nombre, hp, ckpt).to(device).eval()
        del ckpt
        tiempos = []
        print('[BENCHMARK]', nombre, flush=True)
        with torch.no_grad():
            for j, entrada in enumerate(entradas):
                random.seed(SEED+j)
                np.random.seed(SEED+j)
                torch.manual_seed(SEED+j)
                torch.cuda.manual_seed_all(SEED+j)
                data = entrada.clone().to(device)
                data.edge_index = radius_graph(data.pos, r=hp['r'], loop=True,
                                               max_num_neighbors=int(hp['max_neighbors']))
                for k in range(WARMUP + REP):
                    # Proteger los datos originales de posibles cambios in-place.
                    lote = data.clone()
                    torch.cuda.synchronize(device)
                    inicio = time.perf_counter()
                    pred = net(lote)
                    torch.cuda.synchronize(device)
                    fin = time.perf_counter()
                    if k >= WARMUP:
                        tiempos.append((fin-inicio)*1e6)
                    del pred, lote
                del data
                print('  caso %d/%d terminado' % (j+1, N_CASOS), flush=True)
        assert len(tiempos) == N_CASOS * REP and np.isfinite(tiempos).all() and min(tiempos) > 0
        media = float(np.mean(tiempos))
        resultados[nombre] = {'media_us': media, 'n_mediciones': len(tiempos), 'mediciones_us': tiempos}
        print('[OK] %s: %.3f us (n=%d)' % (nombre, media, len(tiempos)), flush=True)
        del net
        torch.cuda.empty_cache()

    columnas += ['Tiempo_inferencia_us', 'N_mediciones_inferencia']
    for fila in filas:
        r = resultados[fila['Modelo']]
        fila['Tiempo_inferencia_us'] = '%.6f' % r['media_us']
        fila['N_mediciones_inferencia'] = r['n_mediciones']
    meta = {'gpu': torch.cuda.get_device_name(device), 'torch': torch.__version__,
            'cuda': torch.version.cuda, 'seed': SEED, 'casos': casos,
            'nodos': NODOS, 'batch_size': 1, 'warmup_por_caso': WARMUP,
            'mediciones_por_caso': REP, 'alcance': 'forward sincronizado; excluye carga, transferencia y grafo inicial',
            'resultados': resultados}
    registro.write_text(json.dumps(meta, indent=2), encoding='utf-8')
    with destino.open('x', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=columnas)
        writer.writeheader()
        writer.writerows(filas)
    print('[CSV]', destino, flush=True)
    print('[REGISTRO]', registro, flush=True)

if __name__ == '__main__':
    main()
