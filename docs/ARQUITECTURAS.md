# Arquitecturas y diseño experimental

## Base común

Graph U-Net de AirfRANS opera sobre un grafo de radio construido a partir de las posiciones de los nodos de la malla CFD. El encoder MLP transforma 7 características a 8 canales latentes; el decoder transforma 8 canales a 4 campos. Entre ambos, el núcleo multiescala agrega información con GraphSAGE, pooling aleatorio, reconstrucción de vecindarios, recuperación de resolución y conexiones de salto.

```mermaid
flowchart LR
    A[7 características] --> E[MLP encoder 7-64-64-8]
    E --> L0[Escala 0: 32000 nodos]
    L0 --> L1[Escala 1: 16000]
    L1 --> L2[Escala 2: 8000]
    L2 --> L3[Escala 3: 4000]
    L3 --> L4[Escala 4: 2000]
    L4 --> U3[Recuperar escala 3]
    U3 --> U2[Recuperar escala 2]
    U2 --> U1[Recuperar escala 1]
    U1 --> U0[Recuperar escala 0]
    L3 -. skip .-> U3
    L2 -. skip .-> U2
    L1 -. skip .-> U1
    L0 -. skip .-> U0
    U0 --> D[MLP decoder 8-64-64-4]
    D --> Y[4 campos por nodo]
```

Esquema de la línea base; tamaños nominales para 32 000 nodos y pooling de 0.5. Radios por escala: 0.05, 0.2, 0.5, 1 y 10 m. Fuente: AirfRANS, apéndice L y configuración de entrenamiento del proyecto.

## Extensiones

- **GUNetGeo**: adaptación de atención geométrica inspirada en GeoANF para incorporar contexto geométrico a las representaciones aprendidas. Archivo: `experimentos_atencion/geoattention.py`.
- **GUNetPhysics**: adaptación de Physics-Attention inspirada en Transolver, cuyo mecanismo publicado agrupa suavemente puntos en representaciones latentes para modelar interacciones. Archivo: `experimentos_atencion/physics_attention.py`.
- **GUNetGeoPhysics**: variante que incorpora los dos mecanismos. Integración: `experimentos_atencion/gunet_attention.py`.

## Parámetros confirmados con los checkpoints finales

| Modelo | Parámetros | Incremento vs GUNet |
|---|---:|---:|
| GUNet | 65 820 | — |
| GUNetGeo | 70 892 | 7.71 % |
| GUNetPhysics | 67 974 | 3.27 % |
| GUNetGeoPhysics | 73 046 | 10.98 % |

## Ubicación y composición de las atenciones

![Cuatro arquitecturas alternativas](figuras/arquitecturas.svg)

`GUNetAttention` hereda de `GUNet` y sustituye únicamente `self.decoder` por un `AttentionDecoder` que conserva el decoder original. El `forward` padre ejecuta el encoder y el núcleo multiescala. La atención recibe el estado Z de forma [N, 8] en la resolución recuperada, inmediatamente antes del decoder MLP. El wrapper conserva temporalmente el objeto `Data` para acceder a `data.x` y `data.surf` y lo libera con `finally`. Se exige un solo caso CFD por batch.

- GUNet: `decoder(Z)`.
- GUNetGeo: `decoder(Zg)`, con `Zg = Z + Linear(concat(Z, GeoAttention(Z, X, surf)))`.
- GUNetPhysics: `decoder(Zp)`, con `Zp = Z + PhysicsAttention(Z)`.
- GUNetGeoPhysics: `decoder(Zgp)`, con `Zgp = Zg + PhysicsAttention(Zg)`. Primero geometría, luego física.

La fusión geométrica es una proyección lineal 16 → 8. No se reemplazan las convoluciones GraphSAGE ni los niveles de pooling. Cada variante se evalúa de forma independiente.

## Mecanismos internos

![Detalle de los mecanismos de atención](figuras/atenciones.svg)

### GeoAttention

Adaptación de la atención cruzada inspirada en GeoANF. Los nodos del dominio generan consultas desde Z; los nodos de superficie, seleccionados mediante `surf`, generan claves y valores desde sus siete características de entrada. El encoder de frontera es 7 → 32 → 32 → 32, con ReLU entre capas. Se usan dos cabezas de dimensión 16, escala 1/√16 y softmax sobre los nodos de frontera. Las cabezas se concatenan y proyectan a 8 canales. La fusión y el residual se aplican en `AttentionDecoder`.

- Hasta 256 nodos de superficie; selección determinista por índices si se supera el límite (no garantiza espaciamiento geométrico uniforme).
- Consultas procesadas en bloques de 512 para limitar memoria.
- Si no hay nodos de pared, GeoAttention devuelve un contexto nulo. La fusión lineal del wrapper puede seguir modificando Z.
- No es una GAT local ni una ponderación explícita de gradientes físicos.

### Physics-Attention

Adaptación del mecanismo slice → attention → deslice de Transolver. Dos proyecciones 8 → 32 producen características de asignación y de contenido, reorganizadas como [2,N,16]. Una proyección 16 → 32 y softmax generan pesos suaves de pertenencia de cada nodo a 32 grupos por cabeza. La temperatura es aprendible, inicializada en 0.5 y acotada entre 0.1 y 5.0 en el forward. Se agregan las características mediante medias ponderadas por grupo; la atención Q/K/V de dimensión 16 opera sobre los tokens [2,32,16]. Los tokens actualizados se redistribuyen a los nodos usando los mismos pesos. La proyección de salida declarada es 32 → 8; la suma residual está en el wrapper.

**Alcance de la revisión:** el volcado compartido de `physics_attention.py` termina justo después de reconstruir el tensor [N,32], sin mostrar la última instrucción `return`. El esquema de proyección final se basa en la declaración `self.out = nn.Linear(inner, dim)`, la suma residual del wrapper y la compatibilidad observada con los checkpoints; verificar `tail -n 8 experimentos_atencion/physics_attention.py` antes de publicar. Las dimensiones por defecto son consistentes con el incremento exacto de parámetros observado (5 072 para Geo + fusión, 2 154 para Physics).

## Interpretación metodológica

Los dos bloques son mecanismos entrenables de aprendizaje profundo, no solucionadores explícitos de las ecuaciones RANS. Physics-Attention agrupa características latentes; no garantiza conservación ni impone residuos de PDE. GeoAttention introduce contexto de frontera; no modifica por sí misma la función de pérdida ni refina la malla. Las decisiones de posición, dimensiones, cabezas y límites de memoria son adaptaciones del proyecto, no una reproducción literal de GeoANF o Transolver.

Referencias: [AirfRANS](https://arxiv.org/abs/2212.07564), [Graph U-Nets](https://proceedings.mlr.press/v97/gao19a.html), [GeoANF](https://doi.org/10.3390/app142210685), [Transolver](https://proceedings.mlr.press/v235/wu24r.html). Véase [REFERENCES.bib](../REFERENCES.bib).

Los archivos `.dot` son las fuentes editables de las figuras; se pueden renderizar con Graphviz (`dot -Tsvg arquitecturas.dot -o arquitecturas.svg`).
