#!/usr/bin/env python3
"""Ejecuta PointNet original en GPU fisica 0 con vigilancia termica.

Compatible con Python 3.9 y el checkpointing de AirfRANS previamente instalado.
No modifica el codigo original, limites de potencia ni ventiladores.
"""
import argparse
import csv
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from datetime import datetime


def stamp():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def say(message):
    print("[CONTROL GPU] {} | {}".format(stamp(), message), flush=True)


def query_gpu(gpu):
    cmd = ["nvidia-smi", "-i", str(gpu),
           "--query-gpu=temperature.gpu,utilization.gpu,power.draw,fan.speed",
           "--format=csv,noheader,nounits"]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=12, check=True)
    lines = [x for x in p.stdout.splitlines() if x.strip()]
    if len(lines) != 1:
        raise ValueError("Salida inesperada de nvidia-smi: {!r}".format(p.stdout))
    fields = next(csv.reader([lines[0]], skipinitialspace=True))
    if len(fields) != 4:
        raise ValueError("Formato inesperado: {!r}".format(lines[0]))
    def num(s):
        try:
            return float(s.strip())
        except (TypeError, ValueError):
            return None
    values = tuple(num(x) for x in fields)
    if values[0] is None:
        raise ValueError("No pude leer temperatura de GPU {}".format(gpu))
    return values  # temp, utilizacion, potencia, ventilador


def siggroup(process, sig):
    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, sig)
    except ProcessLookupError:
        return


def stop_training(process, paused, reason):
    say(reason)
    if process.poll() is not None:
        return
    if paused:
        siggroup(process, signal.SIGCONT)
    siggroup(process, signal.SIGTERM)
    try:
        process.wait(timeout=8)
        return
    except subprocess.TimeoutExpired:
        say("El proceso no terminó con SIGTERM: enviando SIGKILL")
    siggroup(process, signal.SIGKILL)
    try:
        process.wait(timeout=8)
    except subprocess.TimeoutExpired:
        say("ADVERTENCIA: verifica manualmente los procesos de GPU")


def main():
    parser = argparse.ArgumentParser(description="Entrena PointNet con pausas termicas y checkpoints")
    parser.add_argument("--gpu", type=int, default=0, help="GPU FISICA de nvidia-smi; por defecto 0")
    parser.add_argument("--pause-at", type=float, default=86.0, help="Pausar al alcanzar grados Celsius")
    parser.add_argument("--resume-at", type=float, default=80.0, help="Reanudar al bajar a grados Celsius")
    parser.add_argument("--emergency-at", type=float, default=88.0, help="Terminar por seguridad al alcanzar grados Celsius")
    parser.add_argument("--interval", type=float, default=2.0, help="Segundos entre lecturas")
    parser.add_argument("--resume", action="store_true", help="Reanudar desde checkpoint_latest.pt")
    parser.add_argument("--check", action="store_true", help="Solo revisar sensores y configuracion; NO entrena")
    args = parser.parse_args()
    if not (30 <= args.resume_at < args.pause_at < args.emergency_at <= 92):
        parser.error("Se requiere 30 <= resume-at < pause-at < emergency-at <= 92")
    if args.interval < 1 or args.gpu < 0:
        parser.error("interval >= 1 y gpu >= 0")

    repo = Path(__file__).resolve().parent
    root = repo.parent.parent
    if not (repo / "main.py").is_file() or not (repo / "checkpointing.py").is_file():
        parser.error("Coloca este script junto a main.py y checkpointing.py, dentro de codigo/AirfRANS")
    checkpoint = root / "checkpoints/PointNet/full/run_01/checkpoint_latest.pt"
    csv_path = root / "logs/PointNet_GPU{}_temperatura.csv".format(args.gpu)
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        temp, util, watts, fan = query_gpu(args.gpu)
    except Exception as e:
        say("No se pudo consultar la GPU {}: {}".format(args.gpu, e))
        return 2

    say("GPU fisica {}: {:.0f} C, uso={}%, potencia={} W, ventilador={}%; pausa={} C, reanuda={} C, emergencia={} C".format(
        args.gpu, temp, util, watts, fan, args.pause_at, args.resume_at, args.emergency_at))
    say("Checkpoints en {}".format(checkpoint.parent))
    say("Registro termico en {}".format(csv_path))
    if args.check:
        say("Comprobacion OK; NO se ha iniciado un entrenamiento")
        return 0
    if checkpoint.exists() and not args.resume:
        say("YA EXISTE UN CHECKPOINT: para continuarlo ejecuta con --resume. No arranque para evitar sobrescribirlo.")
        return 3
    if args.resume and not checkpoint.exists():
        say("Pediste --resume, pero no existe {}".format(checkpoint))
        return 3
    if temp >= args.pause_at:
        say("La GPU ya esta caliente ({:.0f} C). NO inicio. Espera a que baje de {:.0f} C".format(temp, args.resume_at))
        return 4

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    cmd = [sys.executable, "-u", "main.py", "PointNet", "-t", "full", "-n", "1", "-s", "0", "--checkpoint-every", "5"]
    if args.resume:
        cmd.append("--resume")

    say("Iniciando PointNet original: GPU fisica {} -> cuda:0 en PyTorch".format(args.gpu))
    say("No cierres el supervisor mientras entrenas; usa tmux para desconectarte de SSH")
    process = subprocess.Popen(cmd, cwd=str(repo), env=env, start_new_session=True)
    paused = False
    last_report = 0.0
    error_count = 0
    exit_code = None

    def on_signal(sig, _frame):
        nonlocal exit_code
        say("Señal {} recibida: deteniendo el entrenamiento supervisado".format(sig))
        stop_training(process, paused, "Interrupcion del supervisor")
        exit_code = 128 + sig
        raise SystemExit(exit_code)

    old_int = signal.signal(signal.SIGINT, on_signal)
    old_term = signal.signal(signal.SIGTERM, on_signal)
    try:
        with csv_path.open("a", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            if f.tell() == 0:
                writer.writerow(["fecha", "gpu", "temp_c", "uso_pct", "potencia_w", "ventilador_pct", "estado"])
                f.flush()
            while process.poll() is None:
                try:
                    temp, util, watts, fan = query_gpu(args.gpu)
                    error_count = 0
                except Exception as e:
                    error_count += 1
                    say("ERROR al leer sensores ({}): {}".format(error_count, e))
                    if not paused:
                        siggroup(process, signal.SIGSTOP)
                        paused = True
                        say("PAUSA PREVENTIVA: sin informacion fiable de temperatura")
                    if error_count >= 3:
                        stop_training(process, paused, "EMERGENCIA: 3 fallos consecutivos de sensores; detener")
                        exit_code = 5
                        break
                    time.sleep(args.interval)
                    continue

                if temp >= args.emergency_at:
                    writer.writerow([stamp(), args.gpu, temp, util, watts, fan, "EMERGENCIA"])
                    f.flush()
                    stop_training(process, paused, "EMERGENCIA: {:.0f} C >= {:.0f} C. Proceso detenido; usa el ultimo checkpoint".format(temp, args.emergency_at))
                    exit_code = 6
                    break
                if not paused and temp >= args.pause_at:
                    siggroup(process, signal.SIGSTOP)
                    paused = True
                    say("PAUSADO por temperatura: {:.0f} C >= {:.0f} C (GPU {})".format(temp, args.pause_at, args.gpu))
                elif paused and temp <= args.resume_at:
                    siggroup(process, signal.SIGCONT)
                    paused = False
                    say("REANUDADO: {:.0f} C <= {:.0f} C (GPU {})".format(temp, args.resume_at, args.gpu))

                writer.writerow([stamp(), args.gpu, temp, util, watts, fan, "PAUSADO" if paused else "ENTRENANDO"])
                f.flush()
                now = time.monotonic()
                if now - last_report >= 45:
                    say("GPU {}: {:.0f} C, uso={}%, potencia={} W, ventilador={}%, estado={}".format(
                        args.gpu, temp, util, watts, fan, "PAUSADO" if paused else "ENTRENANDO"))
                    last_report = now
                time.sleep(args.interval)
    finally:
        signal.signal(signal.SIGINT, old_int)
        signal.signal(signal.SIGTERM, old_term)
        if process.poll() is None:
            stop_training(process, paused, "Supervisor finalizando: deteniendo proceso hijo")

    if exit_code is None:
        exit_code = process.wait()
    if exit_code == 0:
        say("Entrenamiento completo; verifica checkpoints y resultados de PointNet")
    else:
        say("Entrenamiento finalizado con codigo {}; para reanudar, revisa checkpoint_latest.pt".format(exit_code))
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
