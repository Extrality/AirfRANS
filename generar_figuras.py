#!/usr/bin/env python3
"""Tablas (metricas del articulo) y figuras desde scores ya calculados.
Sin entrenamiento, sin usar GPU. Se ejecuta desde codigo/AirfRANS.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

MODELOS = ('GUNet', 'GUNetGeo', 'GUNetGeoPhysics', 'GUNetPhysics')


def vector(d, clave, n):
    x = np.asarray(d.get(clave, []), dtype=float).reshape(-1)
    if x.size < n:
        raise ValueError('score.json carece de %s con %s valores: %s' % (clave, n, x))
    return x[:n]


def cargar_modelo(carpeta):
    if not (carpeta / 'DONE.json').exists():
        return None
    with (carpeta / 'score.json').open(encoding='utf-8') as f:
        return json.load(f)


def tabla(modelos, root, out):
    campos = ['Modelo', 'MSE_u_x_vol', 'MSE_u_y_vol', 'MSE_p_vol', 'MSE_nut_vol',
              'MSE_p_superficie', 'Error_rel_CD', 'Error_rel_CL', 'Spearman_CD',
              'Spearman_CL', 'Tiempo_inferencia_s', 'Tiempo_entrenamiento_h', 'N_corridas']
    registros = []
    for nombre in modelos:
        carpeta = root / nombre
        score = cargar_modelo(carpeta)
        if score is None:
            print('[PENDIENTE]', nombre, 'no tiene DONE.json; no se incluiran metricas inventadas.')
            continue
        v = vector(score, 'mean_score_vol', 4)
        s = vector(score, 'mean_score_surf', 4)
        err = vector(score, 'mean_score_force', 2)
        spearman = vector(score, 'spearman_coef_mean', 2)
        meta = json.loads((carpeta / 'DONE.json').read_text(encoding='utf-8'))
        tm = np.asarray(score.get('mean_time', []), dtype=float).reshape(-1)
        tiempo = meta.get('tiempo_entrenamiento_checkpoint_segundos')
        reg = dict(zip(campos, [nombre, *v, s[2], *err, *spearman,
                                  float(tm[0]) if tm.size else '',
                                  float(tiempo)/3600 if tiempo is not None else '', 1]))
        registros.append(reg)
    csv_path = out / 'tabla_full_una_corrida.csv'
    with csv_path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=campos)
        writer.writeheader()
        writer.writerows(registros)
    md = ['# AirfRANS Full: metricas originales (una sola corrida por modelo)', '',
          'Comparacion sobre las 200 simulaciones de test, si DONE.json existe.',
          'No es media ± desviacion estandar entre cinco semillas.', '',
          '| Modelo | MSE ux vol | MSE uy vol | MSE p vol | MSE nut vol | MSE p superficie | Error CD | Error CL | rho CD | rho CL |',
          '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    def fnum(z): return '%.6g' % float(z)
    for r in registros:
        md.append('| ' + ' | '.join([r['Modelo']] +
                  [fnum(r[k]) for k in campos[1:10]]) + ' |')
    md.extend(['', 'La funcion original metrics.Results_test produce MSE,',
               'errores relativos de CD/CL y Spearman de arrastre/sustentacion.',
               'Estos valores NO son las perdidas de validacion del entrenamiento.',
               'Las tablas principales del paper corresponden a una perdida distinta de',
               'la version ponderada del fork; comparar tambien con el apendice N.', ''])
    (out / 'tabla_full_una_corrida.md').write_text('\n'.join(md), encoding='utf-8')
    print('[TABLA]', csv_path)
    return registros


def dispersion(modelos, root, out):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    datos = []
    for nombre in modelos:
        carpeta = root / nombre
        if not (carpeta / 'DONE.json').exists():
            continue
        true = np.load(str(carpeta / 'true_coefs.npy')).reshape(-1, 2)
        pred = np.load(str(carpeta / 'pred_coefs_mean.npy')).reshape(-1, 2)
        if true.shape != pred.shape:
            print('[AVISO]', nombre, 'formas CD/CL distintas; omitiendo')
            continue
        datos.append((nombre, true, pred))
        for k in (0, 1):
            axes[k].scatter(true[:, k], pred[:, k], s=9, alpha=.45, label=nombre)
    for k, label in enumerate(('Arrastre $C_D$', 'Sustentacion $C_L$')):
        if datos:
            limits = np.array([np.r_[t[:, k], p[:, k]] for _, t, p in datos]).ravel()
            limits = limits[np.isfinite(limits)]
            if limits.size:
                lo, hi = np.quantile(limits, [0.005, .995])
                if lo == hi: hi = lo + 1
                pad = (hi-lo)*.08
                axes[k].plot([lo-pad, hi+pad], [lo-pad, hi+pad], 'k--', lw=1, label='Identidad')
        axes[k].set(xlabel='CFD referencia', ylabel='Prediccion', title=label)
        axes[k].grid(alpha=.2)
    if datos:
        axes[0].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(str(out / 'dispersion_CD_CL.png'), dpi=180)
        plt.close(fig)
        print('[FIGURA]', out / 'dispersion_CD_CL.png')
    else:
        plt.close(fig)


def as_surface(a):
    a = np.asarray(a)
    # Original: [2, n_surface, 2] o [1, 2, n_surface, 2].
    if a.ndim == 4 and a.shape[0] == 1:
        a = a[0]
    if a.ndim != 3 or a.shape[0] != 2 or a.shape[-1] != 2:
        raise ValueError('Forma inesperada en coeficientes de superficie: ' + str(a.shape))
    return a


def superficie(modelos, root, out, caso=0):
    fig, axs = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    usados = 0
    plotted_ref = False
    for nombre in modelos:
        carpeta = root / nombre
        ptrue = carpeta / ('true_surf_coefs_%d.npy' % caso)
        ppred = carpeta / ('surf_coefs_%d.npy' % caso)
        if not (ptrue.is_file() and ppred.is_file() and (carpeta / 'DONE.json').is_file()):
            continue
        try:
            orig = as_surface(np.load(str(ptrue)))
            pred = as_surface(np.load(str(ppred)))
            if not plotted_ref:
                for k in (0, 1):
                    axs[k].plot(orig[k, :, 0], orig[k, :, 1], 'k.', ms=2,
                                alpha=.75, label='Referencia CFD')
                plotted_ref = True
            for k in (0, 1):
                axs[k].plot(pred[k, :, 0], pred[k, :, 1], '.', ms=2, alpha=.45,
                            label=nombre)
            usados += 1
        except (ValueError, OSError) as exc:
            print('[AVISO] Perfil superficie %s: %s' % (nombre, exc))
    if usados:
        axs[0].invert_yaxis()
        axs[0].set_ylabel('$C_p$')
        axs[1].set_ylabel('$C_f$ (magnitud)')
        axs[1].set_xlabel('x/c')
        axs[0].legend(fontsize=8)
        axs[0].grid(alpha=.2); axs[1].grid(alpha=.2)
        fig.tight_layout()
        fig.savefig(str(out / ('superficie_caso_%d.png' % caso)), dpi=180)
        print('[FIGURA]', out / ('superficie_caso_%d.png' % caso))
    plt.close(fig)


def capas_limite(modelos, root, out, caso=0):
    fig, axes = plt.subplots(1, 4, figsize=(15, 4.5))
    usados = 0
    for nombre in modelos:
        carpeta = root / nombre
        if not (carpeta / 'DONE.json').is_file():
            continue
        try:
            btrue = np.load(str(carpeta / 'true_bls.npy'))
            bpred = np.load(str(carpeta / 'bls.npy'))
            # Esperado: [caso, 4_x/c, 4_campos, puntos]
            bt = btrue[caso]
            bp = bpred[caso]
            if bp.ndim == 4 and bp.shape[0] == 1:
                bp = bp[0]
            if bt.ndim != 3 or bp.ndim != 3 or bt.shape[0] != 4 or bp.shape[0] != 4:
                raise ValueError('formas: %s %s' % (bt.shape, bp.shape))
            for k, x in enumerate((.2, .4, .6, .8)):
                if usados == 0:
                    axes[k].plot(bt[k, 1], bt[k, 0], 'k-', lw=1.6, label='CFD')
                axes[k].plot(bp[k, 1], bp[k, 0], lw=1, alpha=.75, label=nombre)
                axes[k].set(xlabel=r'$u/U_\infty$', title='x/c = %.1f' % x)
                axes[k].grid(alpha=.2)
            usados += 1
        except (ValueError, OSError, IndexError) as exc:
            print('[AVISO] Capa limite %s: %s' % (nombre, exc))
    if usados:
        axes[0].set_ylabel('Distancia y-y0 [m]')
        axes[0].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(str(out / ('capa_limite_caso_%d.png' % caso)), dpi=180)
        print('[FIGURA]', out / ('capa_limite_caso_%d.png' % caso))
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--modelos', nargs='+', choices=MODELOS, default=list(MODELOS))
    p.add_argument('--caso', type=int, default=0, help='Indice de los 3 casos seleccionados para figuras')
    args = p.parse_args()
    repo = Path(__file__).resolve().parent
    if Path.cwd().resolve() != repo:
        raise SystemExit('Ejecuta desde codigo/AirfRANS')
    root = repo.parents[1] / 'resultados' / 'evaluacion_airfrans' / 'full'
    out = root / 'FIGURAS_Y_TABLAS'
    out.mkdir(parents=True, exist_ok=True)
    tabla(args.modelos, root, out)
    dispersion(args.modelos, root, out)
    superficie(args.modelos, root, out, args.caso)
    capas_limite(args.modelos, root, out, args.caso)
    print('[FIN] Figuras en:', out)


if __name__ == '__main__':
    main()
