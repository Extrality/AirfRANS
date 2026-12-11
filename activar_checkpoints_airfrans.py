#!/usr/bin/env python3
"""Agrega checkpoints recuperables a AirfRANS (fork 6acde64), versión 2.

Uso (desde ProyectoFinal/codigo/AirfRANS):
    python /ruta/activar_checkpoints_airfrans.py

Modifica únicamente main.py y train.py y crea checkpointing.py.
Conserva las copias anteriores en ProyectoFinal/documentacion/originales_pre_checkpoints/.
"""

from __future__ import annotations

import ast
from pathlib import Path
import shutil
import sys

CHECKPOINTING = '''"""Checkpoints atómicos, completos y reanudables para AirfRANS.

Compatible con PyTorch 1.11 / Python 3.9.
"""

import os
import random
import shutil
from pathlib import Path

import numpy as np
import torch


def save_checkpoint(folder, epoch_completed, model, optimizer, scheduler,
                    histories, last_val_loss, last_val_surf,
                    elapsed_seconds, metadata, every=5):
    """Guarda al terminar la época; incluye snapshot y alias latest."""
    if every < 1:
        raise ValueError("every debe ser >= 1")
    total = int(metadata["hparams"]["nb_epochs"])
    if epoch_completed % every != 0 and epoch_completed != total:
        return

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    snapshot = folder / f"epoch_{epoch_completed:04d}.pt"
    pending_snapshot = folder / f".epoch_{epoch_completed:04d}.tmp"
    latest = folder / "checkpoint_latest.pt"
    pending_latest = folder / ".checkpoint_latest.pt.tmp"

    payload = {
        "format_version": 1,
        "epoch_completed": epoch_completed,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "rng_python": random.getstate(),
        "rng_numpy": np.random.get_state(),
        "rng_torch": torch.get_rng_state(),
        "rng_cuda": torch.cuda.get_rng_state_all()
        if any(parameter.is_cuda for parameter in model.parameters()) else None,
        "histories": {key: list(values) for key, values in histories.items()},
        "last_val_loss": float(last_val_loss),
        "last_val_surf": float(last_val_surf),
        "elapsed_seconds": float(elapsed_seconds),
        "metadata": metadata,
    }

    # El rename dentro del mismo filesystem es atómico. Si se interrumpe
    # la escritura, el latest anterior permanece intacto.
    torch.save(payload, str(pending_snapshot))
    os.replace(str(pending_snapshot), str(snapshot))
    shutil.copyfile(str(snapshot), str(pending_latest))
    os.replace(str(pending_latest), str(latest))
    print(f"\\n[CHECKPOINT] Época {epoch_completed}/{total}: {snapshot}", flush=True)


def load_checkpoint(path, model, optimizer, scheduler, expected_metadata):
    """Recupera parámetros, estados de entrenamiento y RNG."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint no encontrado: {path}")

    # Solo cargar checkpoints propios, nunca archivos de procedencia desconocida.
    # PyTorch 2.6+ cambió el valor predeterminado de weights_only.
    try:
        saved = torch.load(str(path), map_location="cpu", weights_only=False)
    except TypeError:  # PyTorch 1.11, sin argumento weights_only
        saved = torch.load(str(path), map_location="cpu")
    if saved.get("format_version") != 1:
        raise ValueError("Formato de checkpoint desconocido")
    if saved.get("metadata") != expected_metadata:
        raise ValueError(
            "Los parámetros/dataset/configuración actuales difieren del checkpoint. "
            "No se puede reanudar con seguridad."
        )

    gpu_states = saved["rng_cuda"]
    if gpu_states is not None and (
        not torch.cuda.is_available() or len(gpu_states) != torch.cuda.device_count()
    ):
        raise ValueError(
            "La cantidad de GPUs visibles cambió desde que se guardó el checkpoint. "
            "Usa la misma configuración de CUDA_VISIBLE_DEVICES."
        )

    model.load_state_dict(saved["model_state_dict"])
    optimizer.load_state_dict(saved["optimizer_state_dict"])
    scheduler.load_state_dict(saved["scheduler_state_dict"])

    random.setstate(saved["rng_python"])
    np.random.set_state(saved["rng_numpy"])
    torch.set_rng_state(saved["rng_torch"])
    if gpu_states is not None:
        torch.cuda.set_rng_state_all(gpu_states)
    return saved
'''


def replace_once(text, old, new, filename):
    count = text.count(old)
    if count != 1:
        raise RuntimeError(
            f"{filename}: no encuentro el bloque esperado exactamente una vez "
            f"(coincidencias={count}). No se modificó ningún archivo."
        )
    return text.replace(old, new, 1)


def patched_train(text):
    name = 'train.py'
    text = replace_once(text,
        'from pathlib import Path\n',
        'from pathlib import Path\nfrom checkpointing import save_checkpoint, load_checkpoint\n', name)
    text = replace_once(text,
        "def main(device, train_dataset, val_dataset, Net, hparams, path, criterion = 'MSE', reg = 1, val_iter = 10, name_mod = 'GraphSAGE', val_sample = True):",
        "def main(device, train_dataset, val_dataset, Net, hparams, path, criterion = 'MSE', reg = 1, val_iter = 10, name_mod = 'GraphSAGE', val_sample = True, checkpoint_dir = None, resume = False, checkpoint_every = 5):", name)

    setup = '''    # Checkpoints: guardar tras una época completa (incluida validación).
    # No modifican la arquitectura, la pérdida ni el scheduler original.
    history = {
        'train_loss_surf_list': train_loss_surf_list,
        'train_loss_vol_list': train_loss_vol_list,
        'loss_surf_var_list': loss_surf_var_list,
        'loss_vol_var_list': loss_vol_var_list,
        'val_surf_list': val_surf_list,
        'val_vol_list': val_vol_list,
        'val_surf_var_list': val_surf_var_list,
        'val_vol_var_list': val_vol_var_list,
    }
    metadata = {
        'hparams': hparams,
        'criterion': criterion,
        'reg': reg,
        'val_iter': val_iter,
        'val_sample': val_sample,
        'model': name_mod,
        'train_count': len(train_dataset),
        'val_count': len(val_dataset),
        'device': str(device),
    }
    if checkpoint_every < 1:
        raise ValueError('checkpoint_every debe ser >= 1')
    start_epoch = 0
    elapsed_prior = 0.0
    val_loss = float('nan')
    val_surf = float('nan')
    ckpt_folder = Path(checkpoint_dir) if checkpoint_dir is not None else None
    if ckpt_folder is not None:
        ckpt_folder.mkdir(parents=True, exist_ok=True)
        latest = ckpt_folder / 'checkpoint_latest.pt'
        if resume:
            saved = load_checkpoint(latest, model, optimizer, lr_scheduler, metadata)
            start_epoch = int(saved['epoch_completed'])
            elapsed_prior = float(saved.get('elapsed_seconds', 0))
            for key, values in saved['histories'].items():
                if key not in history:
                    raise ValueError('Historial desconocido en checkpoint: ' + key)
                history[key][:] = values
            val_loss = saved['last_val_loss']
            val_surf = saved['last_val_surf']
            print(f'[CHECKPOINT] Reanudando desde época {start_epoch} de {hparams["nb_epochs"]}', flush=True)
        elif latest.exists():
            raise FileExistsError(
                f'Ya existe un checkpoint en {latest}. Usa --resume para seguir; '
                'no se sobrescribirá un entrenamiento previo por accidente.'
            )
    elif resume:
        raise ValueError('No se indicó carpeta de checkpoints para reanudar')
    pbar_train = tqdm(range(start_epoch, hparams['nb_epochs']),
                      initial=start_epoch, total=hparams['nb_epochs'], position=0)'''
    text = replace_once(text,
        "    pbar_train = tqdm(range(hparams['nb_epochs']), position=0)", setup, name)

    save = '''        if ckpt_folder is not None:
            save_checkpoint(
                ckpt_folder, epoch + 1, model, optimizer, lr_scheduler,
                history, val_loss, val_surf,
                elapsed_prior + time.time() - start,
                metadata, every=checkpoint_every,
            )
    loss_surf_var_list = np.array(loss_surf_var_list)'''
    text = replace_once(text,
        '    loss_surf_var_list = np.array(loss_surf_var_list)', save, name)
    text = replace_once(text,
        '    time_elapsed = end - start',
        '    time_elapsed = elapsed_prior + end - start', name)
    return text


def patched_main(text):
    """Añade CLI y cambia la llamada train.main por su posición en el AST.

    No depende de espacios exactos ni de cómo se haya dividido la llamada
    original entre líneas, por lo que funciona con el commit 6acde64.
    """
    name = 'main.py'
    arg = '''parser.add_argument('--resume', action='store_true',
                    help='Continuar desde checkpoint_latest.pt')
parser.add_argument('--checkpoint-every', type=int, default=5,
                    help='Guardar checkpoint cada N épocas (default: 5)')
args = parser.parse_args()
if args.checkpoint_every < 1:
    parser.error('--checkpoint-every debe ser >= 1')
if args.resume and args.nmodel != 1:
    parser.error('--resume requiere -n 1; reanuda cada ejecución por separado')'''
    text = replace_once(text, 'args = parser.parse_args()', arg, name)

    tree = ast.parse(text, filename=name)
    assignments = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        if not any(isinstance(t, ast.Name) and t.id == 'model'
                   for t in node.targets):
            continue
        call = node.value
        if (isinstance(call, ast.Call)
                and isinstance(call.func, ast.Attribute)
                and isinstance(call.func.value, ast.Name)
                and call.func.value.id == 'train'
                and call.func.attr == 'main'):
            assignments.append((node, call))

    if len(assignments) != 1:
        raise RuntimeError(
            f'{name}: esperaba una única asignación model = train.main(...); '
            f'encontré {len(assignments)}. No se modificó ningún archivo.'
        )

    assignment, call = assignments[0]
    if any(kw.arg in ('checkpoint_dir', 'resume', 'checkpoint_every')
           for kw in call.keywords):
        raise RuntimeError(
            f'{name}: la llamada ya tiene argumentos de checkpoints. '
            'No se modificó ningún archivo.'
        )

    # Posiciones del AST: permiten editar la llamada independientemente
    # de espacios, comentarios, indentación y saltos de línea.
    lines = text.splitlines(keepends=True)
    offsets = [0]
    for line in lines:
        offsets.append(offsets[-1] + len(line))
    start_call = offsets[call.lineno - 1] + call.col_offset
    end_call = offsets[call.end_lineno - 1] + call.end_col_offset
    original = text[start_call:end_call]
    if not original.rstrip().endswith(')'):
        raise RuntimeError(f'{name}: la llamada train.main no termina en parentesis')

    stripped = original.rstrip()
    body = stripped[:-1].rstrip()
    separator = '' if body.endswith(',') else ','
    new_call = (body + separator + '\n'
                + '                checkpoint_dir = checkpoint_dir, resume = args.resume, '
                + 'checkpoint_every = args.checkpoint_every)')

    prefix = text[:start_call]
    suffix = text[end_call:]
    text = prefix + new_call + suffix

    # Insertar la variable justo antes de la asignación del modelo.
    # Recalcular el inicio de línea en el texto editado (las líneas
    # previas a la llamada no cambiaron).
    original_line_start = offsets[assignment.lineno - 1]
    indent = lines[assignment.lineno - 1][:assignment.col_offset]
    if indent.strip():
        raise RuntimeError(f'{name}: indentación inesperada de model = train.main')
    declaration = (
        indent
        + "checkpoint_dir = osp.join('..', '..', 'checkpoints', "
        + "args.model, args.task, f'run_{i + 1:02d}')\n"
    )
    text = text[:original_line_start] + declaration + text[original_line_start:]
    return text


def main():
    repo = Path.cwd()
    src_train = repo / 'train.py'
    src_main = repo / 'main.py'
    src_helper = repo / 'checkpointing.py'
    if not src_train.is_file() or not src_main.is_file() or not (repo / 'params.yaml').is_file():
        raise RuntimeError('Ejecuta el script desde ProyectoFinal/codigo/AirfRANS')
    if src_helper.exists():
        raise RuntimeError('checkpointing.py ya existe: no sobrescribo una instalación previa')

    old_train = src_train.read_text(encoding='utf-8')
    old_main = src_main.read_text(encoding='utf-8')
    new_train = patched_train(old_train)
    new_main = patched_main(old_main)
    for name, value in (
        ('train.py', new_train), ('main.py', new_main), ('checkpointing.py', CHECKPOINTING)
    ):
        ast.parse(value, filename=name)

    root = repo.parent.parent
    if root.name != 'ProyectoFinal':
        print('ADVERTENCIA: el proyecto no se llama ProyectoFinal; revisa la ruta.', file=sys.stderr)
    backup = root / 'documentacion' / 'originales_pre_checkpoints'
    if (backup / 'train.py').exists() or (backup / 'main.py').exists():
        raise RuntimeError('Ya hay copias originales en ' + str(backup) + '; revisa antes de repetir')
    backup.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src_train, backup / 'train.py')
    shutil.copy2(src_main, backup / 'main.py')
    src_helper.write_text(CHECKPOINTING, encoding='utf-8')
    src_train.write_text(new_train, encoding='utf-8')
    src_main.write_text(new_main, encoding='utf-8')

    print('Checkpoints habilitados correctamente.')
    print('Archivos modificados: main.py, train.py')
    print('Archivo creado: checkpointing.py')
    print('Copias originales:', backup)
    print('Carpeta de checkpoints esperada:', root / 'checkpoints' / 'GraphSAGE' / 'full' / 'run_01')
    print('Siguiente verificación: python -m py_compile main.py train.py checkpointing.py')


def self_test():
    """Prueba local rápida de guardado y reanudación en CPU; no entrena AirfRANS."""
    import tempfile
    import random
    import numpy as np
    import torch
    # Permite probar aunque el instalador se invoque con ruta externa.
    sys.path.insert(0, str(Path.cwd()))
    from checkpointing import save_checkpoint, load_checkpoint

    base = Path.cwd().parent.parent / 'checkpoints'
    base.mkdir(parents=True, exist_ok=True)
    model = torch.nn.Linear(2, 2)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=0.001, total_steps=10)
    loss = model(torch.ones(2, 2)).square().mean()
    loss.backward()
    optimizer.step()
    scheduler.step()
    expected_weights = {k: v.detach().clone() for k, v in model.state_dict().items()}
    metadata = {'hparams': {'nb_epochs': 10}, 'model': 'prueba_cpu'}

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    with tempfile.TemporaryDirectory(prefix='prueba_ckpt_', dir=base) as folder:
        save_checkpoint(folder, 5, model, optimizer, scheduler,
                        {'train_loss_surf_list': [0.2, 0.1]}, 0.1, 0.05,
                        2.0, metadata, every=5)
        assert (Path(folder) / 'epoch_0005.pt').exists()
        assert (Path(folder) / 'checkpoint_latest.pt').exists()
        expected_random = (random.random(), float(np.random.rand()), float(torch.rand(1)))

        restored = torch.nn.Linear(2, 2)
        opt2 = torch.optim.Adam(restored.parameters(), lr=0.001)
        sched2 = torch.optim.lr_scheduler.OneCycleLR(opt2, max_lr=0.001, total_steps=10)
        saved = load_checkpoint(Path(folder) / 'checkpoint_latest.pt',
                                restored, opt2, sched2, metadata)
        assert saved['epoch_completed'] == 5
        assert all(torch.equal(restored.state_dict()[key], value)
                   for key, value in expected_weights.items())
        assert scheduler.last_epoch == sched2.last_epoch
        current_random = (random.random(), float(np.random.rand()), float(torch.rand(1)))
        assert current_random == expected_random

    print('PRUEBA DE CHECKPOINT Y REANUDACION: OK (CPU, sin entrenamiento real)')


if __name__ == '__main__':
    if len(sys.argv) == 2 and sys.argv[1] == '--test':
        self_test()
    elif len(sys.argv) == 1:
        main()
    else:
        raise SystemExit('Uso: python activar_checkpoints_airfrans.py [--test]')
