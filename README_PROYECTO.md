# AirfRANS | Graph U-Net con atención geométrica y física

**Proyecto de Aprendizaje Profundo · Maestría en Ciencia e Ingeniería de la Computación, UNAM**

Ariana Tejeda Sántiz · Eric Diego Calderón Escutia

[Repositorio original](https://github.com/Extrality/AirfRANS) · [Artículo AirfRANS](https://arxiv.org/abs/2212.07564) · [GeoANF](https://doi.org/10.3390/app142210685) · [Transolver](https://proceedings.mlr.press/v235/wu24r.html)

> Extensión académica independiente del proyecto AirfRANS de Florent Bonnet, Jocelyn Ahmed Mazari, Paola Cinnella y Patrick Gallinari. Se conserva el historial del fork, el [README original](README.md) y la [licencia original](LICENSE). No es una implementación oficial de GeoANF ni de Transolver.

## Motivación y objetivo

La dinámica de fluidos computacional (CFD) permite obtener campos aerodinámicos de alta fidelidad, pero su costo limita la evaluación repetida de geometrías. AirfRANS proporciona simulaciones de flujo RANS bidimensional, estacionario e incompresible alrededor de perfiles NACA y un protocolo para evaluar modelos sustitutos de aprendizaje profundo.

Nuestro objetivo es estudiar si incorporar mecanismos de atención inspirados en GeoANF y Transolver al Graph U-Net de AirfRANS mejora la predicción de campos físicos y fuerzas aerodinámicas, manteniendo un incremento moderado de parámetros. En particular, nos interesa la dificultad de recuperar los gradientes de velocidad próximos a la pared y su efecto sobre el arrastre.

## Desarrollo del proyecto

| Etapa | Actividad |
|---|---|
| 1. Reproducción | Entrenamiento de MLP, GraphSAGE, PointNet y GUNet de AirfRANS en la tarea Full. |
| 2. Infraestructura | Guardado y reanudación de checkpoints, registro de tiempos y control térmico de GPU. |
| 3. Extensión | Implementación de tres variantes de GUNet inspiradas en GeoAttention y Physics-Attention. |
| 4. Validación | Pruebas de forward y backward en CPU y entrenamiento piloto de atención geométrica. |
| 5. Entrenamiento | 398 épocas por arquitectura del estudio de ablación. |
| 6. Evaluación | 200 simulaciones de test; métricas y posprocesamiento originales de AirfRANS. |
| 7. Análisis | Verificación de referencias CFD, comparación de errores, perfiles de capa límite y coeficientes aerodinámicos. |
| 8. Costo computacional | Conteo de parámetros, tiempos registrados en checkpoints y benchmark de inferencia sincronizado preparado por separado. |

```mermaid
flowchart LR
    A[AirfRANS original] --> B[Reproducción de cuatro baselines]
    B --> C[Graph U-Net]
    C --> D[Variantes con atención]
    D --> E[Validación y entrenamiento]
    E --> F[Evaluación Full: 200 casos]
    F --> G[Tablas y figuras]
```

## Arquitecturas y estudio de ablación

Las cuatro arquitecturas reciben las siete características por nodo de AirfRANS y predicen las cuatro variables físicas: velocidad horizontal, velocidad vertical, presión reducida y viscosidad turbulenta. Se conserva como referencia el núcleo multiescala de Graph U-Net.

```mermaid
flowchart TB
    X[Entrada: N nodos × 7 características] --> E[Encoder MLP: 7 → 64 → 64 → 8]
    E --> B[Familia Graph U-Net multiescala]
    B --> G[GUNet: sin atención]
    B --> GE[GUNetGeo: GeoAttention]
    B --> PH[GUNetPhysics: Physics-Attention]
    B --> GP[GUNetGeoPhysics: ambas]
    G --> D[Decoder MLP: 8 → 64 → 64 → 4]
    GE --> D
    PH --> D
    GP --> D
    D --> Y[Salida: N nodos × 4 campos]
    classDef base fill:#e8eef6,stroke:#527299,color:#172b45
    classDef geo fill:#fff0d9,stroke:#b77a2b,color:#54380e
    classDef phy fill:#e5f0fb,stroke:#3e78a6,color:#183b58
    classDef both fill:#e3f2e9,stroke:#418260,color:#1d4934
    class G base
    class GE geo
    class PH phy
    class GP both
```

*Esquema funcional del estudio de ablación: las cuatro ramas son modelos alternativos, no capas paralelas de una misma red. No especifica la posición interna de las atenciones. Los bloques concretos se definen en `experimentos_atencion/`.*

<!-- Para sustituir el esquema por una imagen propia de las capas, guardar docs/figuras/arquitecturas.png y usar ![Arquitecturas](docs/figuras/arquitecturas.png). -->

| Modelo | Atención geométrica | Physics-Attention | Parámetros |
|---|:---:|:---:|---:|
| GUNet | No | No | 65 820 |
| GUNetGeo | Sí | No | 70 892 |
| GUNetPhysics | No | Sí | 67 974 |
| GUNetGeoPhysics | Sí | Sí | 73 046 |

GeoAttention se inspira en el tratamiento de la información geométrica de GeoANF (Xiao et al., 2024). Physics-Attention se inspira en la representación de interacciones mediante grupos latentes de puntos de Transolver (Wu et al., 2024). Las variantes son adaptaciones sobre GUNet, no reproducciones de los modelos completos de esos artículos. Physics-Attention es un mecanismo neuronal; su uso por sí solo no impone las ecuaciones RANS ni convierte la red en una PINN.

Más información: [arquitecturas](docs/ARQUITECTURAS.md).

## Configuración experimental

| Configuración | Valor |
|---|---|
| Tarea | Full |
| Simulaciones | 1 000 (720 entrenamiento, 80 validación, 200 test) |
| Nodos por entrada | 32 000 |
| Épocas | 398 |
| Batch size | 1 |
| Learning rate configurado | 0.001 |
| Pérdida | MSE ponderado de volumen y superficie |
| Núcleo | GraphSAGE, cinco escalas |
| Radios (m) | 0.05, 0.2, 0.5, 1, 10 |
| Ratio de pooling | 0.5 en cada reducción |
| Máximo de vecinos | 64 |
| Hardware disponible | Dos NVIDIA GeForce RTX 3090 de 24 GB |
| Entorno observado | Python 3.9, PyTorch 1.11.0+cu113 |
| Corridas independientes | Una por arquitectura |
| Semilla de inferencia | 1729 registrada para la evaluación final de GUNetPhysics |

El protocolo de referencia es el de la versión corregida del artículo (arXiv v3, apéndice N). Las comparaciones con los resultados publicados deben considerar que los autores emplearon cinco entrenamientos independientes.

## Resultados

Resultados propios sobre las mismas 200 simulaciones de test. No corresponden a las tablas de los autores originales. Las referencias de fuerzas CFD se verificaron mediante igualdad exacta de los arreglos exportados.

### MSE de campos normalizados (×10⁻²)

| Arquitectura | uₓ ↓ | uᵧ ↓ | p volumen ↓ | νₜ ↓ | p superficie ↓ |
|---|---:|---:|---:|---:|---:|
| GUNet | 4.4170 | 3.9315 | 0.6967 | 1.8576 | **1.4587** |
| GUNetGeo | **1.9255** | **2.1002** | **0.5960** | 1.6035 | 1.9124 |
| GUNetPhysics | 2.3787 | 2.3939 | 0.6998 | **1.3550** | 1.6096 |
| GUNetGeoPhysics | 2.1620 | 2.2921 | 0.8529 | 1.5068 | 1.5798 |

### Fuerzas aerodinámicas

| Arquitectura | Error relativo CD ↓ | Error relativo CL ↓ | Spearman CD ↑ | Spearman CL ↑ |
|---|---:|---:|---:|---:|
| GUNet | 17.6266 | 0.1787 | 0.07677 | 0.994160 |
| GUNetGeo | **11.0121** | **0.1104** | 0.05061 | **0.997277** |
| GUNetPhysics | 12.8470 | 0.2157 | **0.17973** | 0.994178 |
| GUNetGeoPhysics | 11.5670 | 0.1912 | 0.17496 | 0.995507 |

Los errores relativos se expresan como cocientes, no porcentajes. Las negritas indican el mejor valor de nuestras cuatro arquitecturas, no significancia estadística.

### Costo computacional

| Arquitectura | Parámetros | Entrenamiento registrado (h) |
|---|---:|---:|
| GUNet | 65 820 | 10.335 |
| GUNetGeo | 70 892 | 11.238 |
| GUNetPhysics | 67 974 | 7.570 |
| GUNetGeoPhysics | 73 046 | 11.396 |

La medición de inferencia se separa del evaluador original: `benchmark_inferencia_airfrans.py` utiliza sincronización CUDA y mide llamadas forward sobre 32 000 nodos. Se excluye aquí la latencia hasta verificar sus resultados. Los tiempos de entrenamiento son los registrados en los checkpoints y dependen de las condiciones de hardware y carga.

### Hallazgos

- GUNetGeo reduce el MSE de las componentes de velocidad aproximadamente 56.4 % y 46.6 %, y el error relativo de arrastre 37.5 %, respecto a nuestra reproducción de GUNet.
- GUNetPhysics reduce el MSE de viscosidad turbulenta aproximadamente 27.1 % y obtiene la mayor correlación de Spearman del arrastre entre los modelos evaluados.
- La combinación de atenciones no supera sistemáticamente a las variantes individuales.
- El arrastre y la tracción viscosa superficial continúan siendo difíciles de estimar; las correlaciones de arrastre siguen siendo bajas.

## Visualizaciones

Los resultados físicos se complementan con dispersión de CD y CL, perfiles de capa límite, presión y tracción viscosa superficial, mallas y campos CFD. Las figuras propias seleccionadas pueden publicarse en `resultados_proyecto/figuras/`.

<!-- Descomentar después de copiar las figuras reales al repositorio:
![Dispersión de fuerzas](resultados_proyecto/figuras/dispersion_CD_CL_4modelos.png)
![Perfiles de capa límite](resultados_proyecto/figuras/capa_limite_completa_caso_0.png)
![Coeficientes superficiales](resultados_proyecto/figuras/superficie_completa_caso_0.png)
-->

## Código y reproducción

| Archivo | Función |
|---|---|
| `models/` | Arquitecturas de referencia de AirfRANS |
| `main.py`, `train.py` | Entrenamiento original extendido con gestión de checkpoints |
| `checkpointing.py` | Guardado y restauración de estado de entrenamiento |
| `experimentos_atencion/geoattention.py` | Atención geométrica |
| `experimentos_atencion/physics_attention.py` | Physics-Attention |
| `experimentos_atencion/gunet_attention.py` | Integración de las variantes con GUNet |
| `entrenar_atencion.py` | Entrenamiento de las extensiones |
| `validar_atencion.py` | Validación de forward y backward |
| `evaluar_airfrans.py` | Evaluación de los checkpoints con el evaluador original |
| `generar_figuras.py`, `figuras_malla_flujo.py` | Visualización y resultados |
| `benchmark_inferencia_airfrans.py` | Benchmark sincronizado de inferencia |

Consultar [instrucciones de reproducción](docs/REPRODUCCION.md). El dataset completo, los entornos virtuales, checkpoints intermedios y logs no se incluyen en Git.

## Alcance y limitaciones

El estudio compara una ejecución por arquitectura y una sola tarea (Full), sin establecer significancia estadística entre semillas ni generalización a tareas de extrapolación. La precisión de los campos no garantiza la precisión de sus derivadas espaciales ni de las fuerzas integradas. La auditoría de código y de referencias no sustituye una validación independiente de todos los gradientes. Las visualizaciones de casos particulares no representan por sí solas el comportamiento del conjunto de test.

## Referencias y créditos

1. Bonnet, F., Mazari, J. A., Cinnella, P., & Gallinari, P. (2022). *AirfRANS: High Fidelity Computational Fluid Dynamics Dataset for Approximating Reynolds-Averaged Navier–Stokes Solutions*. NeurIPS Datasets and Benchmarks. [Artículo, versión corregida de 2023](https://arxiv.org/abs/2212.07564). [Código original](https://github.com/Extrality/AirfRANS).
2. Xiao, L., Zhang, M., & Chang, X. (2024). *Learning Airfoil Flow Field Representation via Geometric Attention Neural Field*. Applied Sciences, 14(22), 10685. [DOI](https://doi.org/10.3390/app142210685).
3. Wu, H., Luo, H., Wang, H., Wang, J., & Long, M. (2024). *Transolver: A Fast Transformer Solver for PDEs on General Geometries*. ICML, PMLR 235, 53681–53705. [Artículo](https://proceedings.mlr.press/v235/wu24r.html). [Código original](https://github.com/thuml/Transolver).
4. Gao, H., & Ji, S. (2019). *Graph U-Nets*. ICML, PMLR 97, 2083–2092. [Artículo](https://proceedings.mlr.press/v97/gao19a.html).
5. Hamilton, W., Ying, R., & Leskovec, J. (2017). *Inductive Representation Learning on Large Graphs*. NeurIPS. [Artículo](https://arxiv.org/abs/1706.02216).

Las referencias están disponibles también en [BibTeX](REFERENCES.bib). Si se utiliza el dataset o el código de AirfRANS, se debe citar el trabajo de Bonnet et al. Se mantienen los avisos de licencia y atribución originales (ODbL 1.0). Los resultados y modificaciones académicas de esta rama se distinguen de los aportes originales de los trabajos citados.

## Figuras experimentales

### Predicción de arrastre y sustentación

![Coeficientes aerodinámicos](resultados_proyecto/figuras/dispersion_CD_CL_4modelos.png)

### Perfiles de capa límite

![Capa límite](resultados_proyecto/figuras/capa_limite_completa_caso_0.png)

### Presión y tracción viscosa superficial

![Superficie](resultados_proyecto/figuras/superficie_completa_caso_0.png)


---

## Arquitecturas implementadas

Los mecanismos de atención se incorporan después del núcleo
multiescala de Graph U-Net y antes del decoder MLP original.

En la variante combinada, GeoAttention se ejecuta primero
y Physics-Attention después.

![Arquitecturas GUNet](docs/figuras/arquitecturas.svg)

### Mecanismos de atención

![GeoAttention y Physics-Attention](docs/figuras/atenciones.svg)

Estas implementaciones son adaptaciones inspiradas en GeoANF
y Transolver, respectivamente, y no reproducciones completas
de dichas arquitecturas.

La atención física opera sobre representaciones latentes;
no impone explícitamente las ecuaciones RANS.

Para consultar las dimensiones, operaciones y detalles de
implementación, véase [Arquitecturas](docs/ARQUITECTURAS.md).

