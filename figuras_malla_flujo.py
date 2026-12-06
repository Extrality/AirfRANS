#!/usr/bin/env python3
"""Figuras reales de malla, campos y lineas de corriente, SIN metricas nuevas.
Utiliza los .vtu/.vtp de AirfRANS y las predicciones exportadas por Results_test.
'Flujo optico' no describe un RANS estacionario: graficamos campo de velocidades.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.path import Path as MplPath
import numpy as np

MODELOS = ('GUNet', 'GUNetGeo', 'GUNetGeoPhysics', 'GUNetPhysics')


def abrir_mallas(root, case):
    import pyvista as pv
    folder = root / 'datos' / 'Dataset' / case
    meshfile = folder / (case + '_internal.vtu')
    foilfile = folder / (case + '_aerofoil.vtp')
    # Dataset en el repo es symlink ../.. -> datos/Dataset
    if not meshfile.is_file():
        folder = root / 'codigo' / 'AirfRANS' / 'Dataset' / case
        meshfile = folder / (case + '_internal.vtu')
        foilfile = folder / (case + '_aerofoil.vtp')
    if not (meshfile.is_file() and foilfile.is_file()):
        raise FileNotFoundError('No se encuentra malla CFD para %s: %s' % (case, meshfile))
    return pv.read(str(meshfile)), pv.read(str(foilfile))


def malla(mesh, foil, out, nombre):
    pts = np.asarray(mesh.points)[:, :2]
    cells = np.asarray(mesh.cells, dtype=np.int64)
    # Las celdas de VTK se representan como [nvert, indice_0, ..., indice_{nvert-1}].
    # Dibujamos una submuestra de aristas reales, NO conectividad inventada.
    segments = []
    stride = max(1, int(mesh.n_cells / 45000))
    pos = 0
    idx = 0
    while pos < len(cells):
        n = int(cells[pos]); indices = cells[pos+1:pos+1+n]
        pos += n+1
        if n >= 3 and idx % stride == 0 and (indices >= 0).all() and (indices < len(pts)).all():
            poly = pts[indices]
            if np.isfinite(poly).all() and (poly[:, 0].max() >= -.05) and (poly[:, 0].min() <= 1.05) and (poly[:, 1].max() >= -.20) and (poly[:, 1].min() <= .20):
                for k in range(n):
                    segments.append((poly[k], poly[(k+1) % n]))
        idx += 1
    fig, ax = plt.subplots(figsize=(12, 4.3))
    if segments:
        ax.add_collection(LineCollection(segments, colors='#8794a4', linewidths=.22, alpha=.48))
    else:
        # Modo seguro si el VTK no expone celdas: puntos reales, sin afirmar conectividad.
        near = (np.abs(pts[:, 1]) < .2) & (pts[:, 0] > -.05) & (pts[:, 0] < 1.05)
        ax.scatter(pts[near, 0], pts[near, 1], s=.3, alpha=.6)
    foil_xy = np.asarray(foil.points)[:, :2]
    ax.plot(foil_xy[:, 0], foil_xy[:, 1], color='black', lw=1.2)
    ax.set(xlim=(-.05, 1.05), ylim=(-.20, .20), xlabel='x [m]', ylabel='y [m]',
           title='Malla CFD real alrededor de %s' % nombre)
    ax.set_aspect('equal')
    fig.tight_layout(); fig.savefig(str(out / ('malla_%s.png' % nombre)), dpi=220)
    plt.close(fig)
    print('[FIGURA]', out / ('malla_%s.png' % nombre))


def variables(mesh):
    dat = mesh.point_data
    faltan = [key for key in ('U','p','nut') if key not in dat]
    if faltan:
        raise KeyError('Malla no contiene campos esperados: %s; disponibles=%s' % (faltan, list(dat.keys())))
    u = np.asarray(dat['U'])
    return [u[:, 0], u[:, 1], np.asarray(dat['p']).reshape(-1), np.asarray(dat['nut']).reshape(-1)]


def campos(ref, pred, foil, out, nombre, case):
    coords = np.asarray(ref.points)[:, :2]
    if len(coords) != pred.n_points or not np.allclose(coords, np.asarray(pred.points)[:, :2], atol=1e-8):
        raise ValueError('VTU predicho y referencia no coinciden en geometria y orden de nodos')
    campos_ref = variables(ref); campos_pred = variables(pred)
    rng = np.random.RandomState(114)
    indices = np.arange(len(coords))
    if len(indices) > 28000:
        indices = np.sort(rng.choice(indices, 28000, replace=False))
    foil_xy = np.asarray(foil.points)[:, :2]
    fig, axes = plt.subplots(4, 3, figsize=(13, 13), sharex=True, sharey=True)
    names = ['$u_x$', '$u_y$', '$p$', r'$\nu_t$']
    for k, (a, b) in enumerate(zip(campos_ref, campos_pred)):
        valid = np.isfinite(a[indices]) & np.isfinite(b[indices])
        idc = indices[valid]
        if not len(idc): continue
        lo, hi = np.percentile(np.r_[a[idc], b[idc]], [1, 99])
        if lo == hi: hi = lo + 1
        err = np.abs(a[idc] - b[idc])
        for j, v in enumerate((a[idc], b[idc], err)):
            sc = axes[k, j].scatter(coords[idc, 0], coords[idc, 1], c=v, s=.45,
                                   cmap='viridis' if j != 2 else 'magma', linewidths=0,
                                   vmin=lo if j != 2 else 0,
                                   vmax=hi if j != 2 else np.percentile(err, 99))
            axes[k, j].plot(foil_xy[:, 0], foil_xy[:, 1], color='black', lw=.75)
            fig.colorbar(sc, ax=axes[k,j], shrink=.65)
            axes[k, j].set(xlim=(-.5, 1.6), ylim=(-.45,.45), aspect='equal')
            if k == 0: axes[k, j].set_title(('CFD', nombre, '|Error|')[j])
            if j == 0: axes[k, j].set_ylabel(names[k] + '\ny [m]')
            if k == 3: axes[k, j].set_xlabel('x [m]')
    fig.suptitle('Campos reales y predichos: %s' % case)
    fig.tight_layout()
    fig.savefig(str(out / ('campos_%s_%s.png' % (nombre,case))), dpi=170)
    plt.close(fig)
    print('[FIGURA]', out / ('campos_%s_%s.png' % (nombre,case)))


def campo_corriente(ref, pred, foil, out, nombre, case):
    from scipy.interpolate import griddata
    pts = np.asarray(ref.points)[:, :2]
    rng = np.random.RandomState(314)
    idx = np.arange(len(pts))
    if len(idx) > 45000:
        idx = np.sort(rng.choice(idx, 45000, replace=False))
    x, y = np.meshgrid(np.linspace(-.35, 1.5, 220), np.linspace(-.28,.28, 130))
    foil_xy = np.asarray(foil.points)[:, :2]
    # La mascara de interior solo es aproximada si la secuencia VTP no cierra poligono.
    inside = MplPath(foil_xy).contains_points(np.c_[x.ravel(), y.ravel()]).reshape(x.shape)
    fig, axs = plt.subplots(2,1, figsize=(12,6.4), sharex=True, sharey=True)
    for ax, mesh, label in zip(axs,(ref,pred),('CFD referencia',nombre)):
        vel = np.asarray(mesh.point_data['U'])[:, :2]
        ux = griddata(pts[idx], vel[idx,0], (x,y), method='linear', fill_value=np.nan)
        uy = griddata(pts[idx], vel[idx,1], (x,y), method='linear', fill_value=np.nan)
        ux[inside] = np.nan; uy[inside] = np.nan
        speed = np.sqrt(ux**2+uy**2)
        u = np.ma.masked_invalid(ux); v = np.ma.masked_invalid(uy)
        speed = np.ma.masked_invalid(speed)
        ax.streamplot(x[0],y[:,0],u,v,color=speed,density=1.1,
                      cmap='viridis',linewidth=.7,arrowsize=.7)
        ax.plot(foil_xy[:,0],foil_xy[:,1],color='black',lw=1.7)
        ax.set(title=label, ylabel='y [m]', xlim=(-.35,1.5), ylim=(-.28,.28))
        ax.set_aspect('equal')
    axs[-1].set_xlabel('x [m]')
    fig.suptitle('Lineas de corriente del campo estacionario — NO flujo optico')
    fig.tight_layout()
    fig.savefig(str(out / ('corrientes_%s_%s.png' % (nombre,case))), dpi=170)
    plt.close(fig)
    print('[FIGURA]', out / ('corrientes_%s_%s.png' % (nombre,case)))


def main():
    p = argparse.ArgumentParser(description='Malla CFD + campo de velocidades y corrientes (sin entrenar)')
    p.add_argument('--caso', type=str, default=None, help='Nombre exacto de la simulacion; default: primer caso con .vtu predicho')
    p.add_argument('--modelo', choices=MODELOS, default='GUNetGeo', help='Modelo con .vtu ya evaluado')
    p.add_argument('--solo-malla', action='store_true', help='Generar malla aun sin predicciones')
    p.add_argument('--sin-corrientes', action='store_true')
    args = p.parse_args()
    repo = Path(__file__).resolve().parent
    if Path.cwd().resolve() != repo:
        raise SystemExit('Ejecuta el script desde codigo/AirfRANS')
    root = repo.parents[1]
    dest = root / 'resultados' / 'evaluacion_airfrans' / 'full' / 'FIGURAS_Y_TABLAS'
    dest.mkdir(parents=True,exist_ok=True)
    resultados = root / 'resultados' / 'evaluacion_airfrans' / 'full' / args.modelo
    pred_files = sorted(resultados.glob('*_0.vtu'))
    if args.caso:
        case = args.caso
    elif pred_files:
        case = pred_files[0].name[:-6] # quita '_0.vtu'
    else:
        manifest = json.loads((repo/'Dataset'/'manifest.json').read_text(encoding='utf-8'))
        case = manifest['full_test'][0]
    print('[CASO]', case)
    ref, foil = abrir_mallas(root, case)
    malla(ref,foil,dest,case)
    if args.solo_malla:
        return
    pred_file = resultados / (case + '_0.vtu')
    if not pred_file.is_file():
        raise SystemExit('Falta %s. Ejecuta evaluar_airfrans.py primero para este modelo, o usa --solo-malla.' % pred_file)
    import pyvista as pv
    pred = pv.read(str(pred_file))
    campos(ref,pred,foil,dest,args.modelo,case)
    if not args.sin_corrientes:
        campo_corriente(ref,pred,foil,dest,args.modelo,case)
    print('[FIN] Figuras:', dest)


if __name__ == '__main__':
    main()
