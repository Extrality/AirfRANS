# Reproducción experimental

## Entorno y datos

Conservar la estructura `ProyectoFinal/codigo/AirfRANS`, con `Dataset/manifest.json` en la raíz del repositorio y `checkpoints/`, `logs/`, `resultados/` dos niveles por encima. Descargar el dataset desde las instrucciones del [repositorio original](https://github.com/Extrality/AirfRANS). El entorno original publicado indica Python 3.9.12, PyTorch 1.11.0 con CUDA 11.3, PyTorch Geometric 2.0.4, PyVista 0.36.1 y Seaborn 0.11.2. El entorno observado del proyecto utiliza Python 3.9 y PyTorch 1.11.0+cu113; consultar las versiones instaladas antes de reproducir.

```bash
# Desde codigo/AirfRANS, con un entorno previamente instalado:
source ../../.venv/bin/activate
python -c 'import torch; print(torch.__version__, torch.cuda.is_available())'
nvidia-smi
```

## Reproducir las líneas base

Ejemplos para entrenamientos nuevos, no para sobrescribir los ya completados. Revisar `params.yaml` antes de ejecutar.

```bash
CUDA_VISIBLE_DEVICES=0 python -u main.py MLP -t full -n 1 -w 1 --checkpoint-every 5
CUDA_VISIBLE_DEVICES=0 python -u main.py GraphSAGE -t full -n 1 -w 1 --checkpoint-every 5
CUDA_VISIBLE_DEVICES=0 python -u main.py PointNet -t full -n 1 -w 1 --checkpoint-every 5
CUDA_VISIBLE_DEVICES=0 python -u main.py GUNet -t full -n 1 -w 1 --checkpoint-every 5
```

Si existe un checkpoint compatible, utilizar `--resume` con la misma configuración. El guardado incluye estado del modelo, optimizador, scheduler, historiales y estados de aleatoriedad. Los lanzadores térmicos son auxiliares específicos del servidor, no requisitos universales.

## Extensiones

```bash
python validar_atencion.py --only-blocks
python validar_atencion.py
python entrenar_atencion.py --help
```

Seleccionar una GPU libre y ejecutar las variantes de manera independiente, confirmando las opciones disponibles en `--help`:

```bash
CUDA_VISIBLE_DEVICES=0 python -u entrenar_atencion.py --variant geo --task full --checkpoint-every 5
CUDA_VISIBLE_DEVICES=0 python -u entrenar_atencion.py --variant physics --task full --checkpoint-every 5
CUDA_VISIBLE_DEVICES=0 python -u entrenar_atencion.py --variant both --task full --checkpoint-every 5
```

El experimento final utiliza 398 épocas. No volver a ejecutar estos comandos sobre entrenamientos terminados.

## Evaluar checkpoints

```bash
CUDA_VISIBLE_DEVICES="" python -u evaluar_airfrans.py --check --modelos GUNet GUNetGeo GUNetPhysics GUNetGeoPhysics
python evaluar_airfrans.py --help
CUDA_VISIBLE_DEVICES=0 python -u evaluar_airfrans.py --gpu 0 --modelos GUNet GUNetGeo GUNetPhysics GUNetGeoPhysics --casos-figuras 3 --seed 1729
```

Evaluar solamente los modelos cuyos resultados aún no estén disponibles. Las métricas se almacenan en `../../resultados/evaluacion_airfrans/full/<modelo>/score.json`; `DONE.json` registra metadatos. Los arreglos `true_coefs.npy`, `pred_coefs_mean.npy`, `true_bls.npy`, `bls.npy` y perfiles superficiales permiten verificar y visualizar resultados sin nueva inferencia.

## Figuras y costo computacional

```bash
python generar_figuras.py --modelos GUNet GUNetGeo GUNetPhysics GUNetGeoPhysics --caso 0
```

El script anterior genera figuras y tablas auxiliares. Las figuras finales de cuatro modelos, con capa límite completa y escala logarítmica de tracción, fueron generadas adicionalmente a partir de los arreglos exportados. Conservar esos productos en una carpeta de resultados propia.

El benchmark sincronizado requiere el CSV consolidado `../../resultados/evaluacion_airfrans/full/RESULTADOS_DEFINITIVOS/TABLA_CONSOLIDADA_FINAL_4_MODELOS.csv`. Utiliza el mismo dispositivo para todas las variantes y no modifica `score.json`.

```bash
CUDA_VISIBLE_DEVICES=0 python -u benchmark_inferencia_airfrans.py
```

Medición propuesta: 10 casos, 32 000 nodos, cinco llamadas de calentamiento y 20 mediciones por caso y modelo. El tiempo corresponde al forward sincronizado, no a la simulación completa. No utilizar los tiempos de `Infer_test` sin corrección, pues el acumulador se reinicia y no sincroniza CUDA.
