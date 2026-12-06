"""Checkpoints atómicos, completos y reanudables para AirfRANS.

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
    print(f"\n[CHECKPOINT] Época {epoch_completed}/{total}: {snapshot}", flush=True)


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
