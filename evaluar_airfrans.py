#!/usr/bin/env python3
"""Evaluacion SIN entrenamiento usando exactamente metrics.Results_test de AirfRANS.

Se ejecuta desde codigo/AirfRANS. Compatible con Python 3.9 / PyTorch 1.11.
No toca checkpoints, main.py, train.py ni el registro de entrenamiento.
"""
import argparse
import copy
import json
import random
from pathlib import Path
import time

import numpy as np
import torch
import yaml

MODELOS = ('GUNet', 'GUNetGeo', 'GUNetGeoPhysics', 'GUNetPhysics')
VARIANTES = {'GUNetGeo': 'geo', 'GUNetGeoPhysics': 'both', 'GUNetPhysics': 'physics'}
EPOCAS = 398


def rutas():
    repo = Path(__file__).resolve().parent
    # Este archivo se coloca en la raiz codigo/AirfRANS, junto a main.py
    return repo, repo.parents[1], repo / 'Dataset'


def cargar_ckpt(ruta):
    # Solo archivos de checkpoints creados por el usuario; torch.load usa pickle.
    return torch.load(str(ruta), map_location='cpu')


def preparar_modelo(nombre, hparams, ckpt):
    from models.MLP import MLP
    encoder = MLP(hparams['encoder'], batch_norm=False)
    decoder = MLP(hparams['decoder'], batch_norm=False)
    if nombre == 'GUNet':
        from models.GUNet import GUNet
        net = GUNet(hparams, encoder, decoder)
    else:
        from experimentos_atencion.gunet_attention import GUNetAttention
        # Valores del lanzador entrenar_atencion.py (por defecto):
        net = GUNetAttention(hparams, encoder, decoder,
                            variant=VARIANTES[nombre],
                            max_boundary=256, query_chunk=512, slices=32)
    net.load_state_dict(ckpt['model_state_dict'], strict=True)
    return net


def leer_estado(nombre, repo, root):
    ruta = root / 'checkpoints' / nombre / 'full' / 'run_01' / 'epoch_0398.pt'
    if not ruta.is_file():
        return None, ruta, 'FALTA epoch_0398.pt'
    try:
        ckpt = cargar_ckpt(ruta)
        if not isinstance(ckpt, dict) or 'model_state_dict' not in ckpt:
            return None, ruta, 'checkpoint sin model_state_dict'
        epoca = int(ckpt.get('epoch_completed', -1))
        if epoca != EPOCAS:
            return ckpt, ruta, 'epoch_completed=%d (esperado 398)' % epoca
    except Exception as e:
        return None, ruta, 'ERROR leyendo checkpoint: %s' % e
    return ckpt, ruta, 'OK'


def cli():
    p = argparse.ArgumentParser(description='Evaluacion original AirfRANS (NO entrena)')
    p.add_argument('--check', action='store_true', help='Solo comprueba artefactos; no usa GPU')
    p.add_argument('--modelos', nargs='+', choices=MODELOS,
                   default=['GUNet', 'GUNetGeo', 'GUNetGeoPhysics'],
                   help='GUNetPhysics es opcional; anadir cuando tenga epoch_0398.pt')
    p.add_argument('--gpu', type=int, default=1,
                   help='GPU fisica si no se establece CUDA_VISIBLE_DEVICES; por defecto 1')
    p.add_argument('--cpu', action='store_true', help='Evaluacion en CPU (puede tardar mucho)')
    p.add_argument('--casos-figuras', type=int, default=3,
                   help='Casos para figuras (NO limita los 200 casos usados en metricas)')
    p.add_argument('--seed', type=int, default=1729, help='Semilla para inferencia y eleccion de figuras')
    p.add_argument('--recalcular', action='store_true', help='Permite volver a evaluar un modelo ya completo')
    args = p.parse_args()
    if not 1 <= args.casos_figuras <= 200:
        p.error('--casos-figuras debe estar entre 1 y 200')
    if len(set(args.modelos)) != len(args.modelos):
        p.error('No repitas modelos')
    return args


def main():
    args = cli()
    repo, root, data_dir = rutas()
    if Path.cwd().resolve() != repo.resolve():
        raise SystemExit('Entra primero a codigo/AirfRANS con cd, luego ejecuta el script.')
    if not (repo / 'metrics.py').is_file() or not (repo / 'dataset.py').is_file():
        raise SystemExit('Faltan metrics.py/dataset.py del fork; no se pueden usar las metricas originales.')
    manifest_file = data_dir / 'manifest.json'
    if not manifest_file.is_file():
        raise SystemExit('Falta Dataset/manifest.json (enlace de datos original).')
    manifest = json.loads(manifest_file.read_text(encoding='utf-8'))
    train_names = manifest['full_train']
    test_names = manifest['full_test']
    if len(train_names) != 800 or len(test_names) != 200:
        raise SystemExit('La particion difiere de Full (800/200). No evaluar sin revisar.')
    with (repo / 'params.yaml').open(encoding='utf-8') as f:
        params_local = yaml.safe_load(f)['GUNet']
    print('[DATOS] Full: %d entrenamiento original, %d test' % (len(train_names), len(test_names)), flush=True)
    print('[EVALUADOR] Usaremos metrics.Results_test original, n_figuras=%d.' % args.casos_figuras, flush=True)
    if args.check:
        for nombre in args.modelos:
            ckpt, ruta, estado = leer_estado(nombre, repo, root)
            print('[CHECK] %-18s %s | %s' % (nombre, estado, ruta), flush=True)
            if estado == 'OK':
                print('        val_loss=%s, tiempo_horas=%s, pesos=%d' % (
                    ckpt.get('last_val_loss'),
                    round(float(ckpt.get('elapsed_seconds', 0))/3600, 3),
                    len(ckpt['model_state_dict'])), flush=True)
                try:
                    hparams = copy.deepcopy(ckpt.get('metadata', {}).get('hparams') or params_local)
                    net = preparar_modelo(nombre, hparams, ckpt)
                    print('        arquitectura + pesos: OK | parametros=%d' %
                          sum(p.numel() for p in net.parameters()), flush=True)
                    del net
                except Exception as exc:
                    print('        ERROR arquitectura/pesos: %s' % exc, flush=True)
        print('[CHECK] No se cargo el dataset CFD completo ni se utilizo CUDA.')
        return

    # Comprobacion previa de TODOS los modelos antes de trabajo pesado.
    saves = {}
    for nombre in args.modelos:
        ckpt, ruta, estado = leer_estado(nombre, repo, root)
        if estado != 'OK':
            raise SystemExit('%s: %s. No se evaluara un checkpoint incompleto.' % (nombre, estado))
        saves[nombre] = (ckpt, ruta)
    if args.cpu:
        device = 'cpu'
    else:
        if not torch.cuda.is_available():
            raise SystemExit('No hay CUDA. Usa --cpu si deseas evaluar en CPU.')
        if args.gpu < 0 or args.gpu >= torch.cuda.device_count():
            raise SystemExit('GPU logica %d no visible. Revisa CUDA_VISIBLE_DEVICES.' % args.gpu)
        device = 'cuda:%d' % args.gpu
    print('[GPU] Dispositivo:', device, flush=True)
    print('[AVISO] La evaluacion completa usa LOS 200 casos de test; puede tardar horas.')

    from dataset import Dataset
    import metrics

    # EXACTAMENTE la normalizacion usada por main.py del fork: 720 casos para train,
    # 80 para validacion; no ajustar usando test.
    nval = int(0.1 * len(train_names))
    print('[NORMALIZACION] Calculando estadisticas en %d casos de entrenamiento (sin test).' % (len(train_names)-nval), flush=True)
    _, coef_norm = Dataset(train_names[:-nval], norm=True, sample=None)
    output_root = root / 'resultados' / 'evaluacion_airfrans' / 'full'
    output_root.mkdir(parents=True, exist_ok=True)

    for nombre in args.modelos:
        carpeta = output_root / nombre
        done = carpeta / 'DONE.json'
        if done.is_file() and not args.recalcular:
            print('[OMITIDO] %s ya tiene DONE.json. Para recalcular usa --recalcular.' % nombre, flush=True)
            continue
        carpeta.mkdir(parents=True, exist_ok=True)
        ckpt, ruta = saves[nombre]
        hparams = copy.deepcopy(ckpt.get('metadata', {}).get('hparams') or params_local)
        if int(hparams['nb_epochs']) != EPOCAS:
            raise SystemExit('%s: hiperparametros en checkpoint no corresponden a 398 epocas' % nombre)
        net = preparar_modelo(nombre, hparams, ckpt).to(device).eval()
        print('\n[EVALUANDO] %s | checkpoint: %s' % (nombre, ruta), flush=True)
        # Mismo muestreo y mismos casos seleccionados para figuras en cada arquitectura.
        # No existe una semilla por defecto publicada, se fija y documenta para comparabilidad.
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)
        inicio = time.time()
        resultados = metrics.Results_test(
            device, [[net]], [hparams], coef_norm,
            str(data_dir), str(carpeta), n_test=args.casos_figuras,
            criterion='MSE', x_bl=[.2, .4, .6, .8], s='full_test')
        tc, pred, std_pred, surf_true, surf_pred, bl_true, bl_pred = resultados
        np.save(str(carpeta / 'true_coefs.npy'), np.asarray(tc))
        np.save(str(carpeta / 'pred_coefs_mean.npy'), np.asarray(pred))
        np.save(str(carpeta / 'pred_coefs_std.npy'), np.asarray(std_pred))
        for idx, item in enumerate(surf_true):
            np.save(str(carpeta / ('true_surf_coefs_%d.npy' % idx)), np.asarray(item))
        for idx, item in enumerate(surf_pred):
            np.save(str(carpeta / ('surf_coefs_%d.npy' % idx)), np.asarray(item))
        np.save(str(carpeta / 'true_bls.npy'), np.asarray(bl_true))
        np.save(str(carpeta / 'bls.npy'), np.asarray(bl_pred))
        # Documentar exactamente las elecciones y las fuentes del calculo.
        meta = {
            'modelo': nombre, 'epoch_completed': ckpt['epoch_completed'],
            'checkpoint': str(ruta), 'training_hparams': hparams,
            'seed_inferencia': args.seed, 'n_test_total': len(test_names),
            'n_figuras': args.casos_figuras,
            'evaluador': 'metrics.Results_test original (AirfRANS)',
            'no_entrenamiento': True,
            'tiempo_evaluacion_segundos': time.time() - inicio,
            'tiempo_entrenamiento_checkpoint_segundos': ckpt.get('elapsed_seconds'),
            'nota': 'Una semilla de entrenamiento; no reportar std entre 5 corridas.'}
        (carpeta / 'DONE.json').write_text(json.dumps(meta, indent=2, default=str), encoding='utf-8')
        print('[EVALUACION COMPLETA]', nombre, 'en', carpeta, flush=True)
        del net
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    print('\n[LISTO] Ejecuta: python generar_figuras.py')


if __name__ == '__main__':
    main()
