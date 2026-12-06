"""GUNet con GeoAttention / Physics-Attention en la entrada al decoder.

No modifica models/GUNet.py y conserva todo el grafo, encoder, upsampling,
loss y procedimiento de entrenamiento del fork original de AirfRANS.

Advertencia metodologica: insertar bloques nuevos antes del decoder es
una adaptacion propia de integracion, no una arquitectura publicada por
GeoANF o Transolver ni una reproduccion literal de sus modelos completos.
"""

import torch
from torch import nn

from models.GUNet import GUNet
from .geoattention import GeoAttention
from .physics_attention import PhysicsAttention


VARIANT_NAMES = {
    'geo': 'GUNetGeo',
    'physics': 'GUNetPhysics',
    'both': 'GUNetGeoPhysics',
}


class AttentionDecoder(nn.Module):
    def __init__(self, original_decoder, dim, variant, max_boundary=256,
                 query_chunk=512, slices=32):
        super().__init__()
        if variant not in VARIANT_NAMES:
            raise ValueError('Variante invalida: ' + repr(variant))
        self.original_decoder = original_decoder
        self.dim = dim
        self.variant = variant
        self.context = None  # Solo durante el forward; nunca se guarda un Data en el modulo
        self.geo = (GeoAttention(dim=dim, max_boundary=max_boundary,
                                 query_chunk=query_chunk)
                    if variant in ('geo', 'both') else None)
        self.physics = (PhysicsAttention(dim=dim, slices=slices)
                        if variant in ('physics', 'both') else None)
        # Para fusion GeoANF concatena caracteristicas del punto y de la pared.
        # Se proyecta de 2*dim a dim antes de entregar la entrada original al decoder.
        self.geo_fuse = nn.Linear(dim * 2, dim) if self.geo is not None else None

    def forward(self, z):
        if self.context is None:
            raise RuntimeError('AttentionDecoder se llamo sin contexto CFD')
        if z.ndim != 2 or z.shape[1] != self.dim:
            raise RuntimeError(
                'El GUNet de este fork entrega al decoder una dimension distinta '
                'de la esperada: recibido %s, esperado [N,%d]. No entrenar.' %
                (tuple(z.shape), self.dim))
        data = self.context
        if data.x.shape[0] != z.shape[0] or data.surf.numel() != z.shape[0]:
            raise RuntimeError('Cantidad de nodos GUNet y datos CFD no coinciden')
        batch = getattr(data, 'batch', None)
        if batch is not None and batch.numel() and int(batch.max().item()) > 0:
            raise RuntimeError('Solo batch_size=1; evitar mezclar dos casos CFD en atencion')
        if self.geo is not None:
            g = self.geo(z, data.x, data.surf)
            z = z + self.geo_fuse(torch.cat((z, g), dim=-1))
        if self.physics is not None:
            z = z + self.physics(z)
        return self.original_decoder(z)


class GUNetAttention(GUNet):
    def __init__(self, hparams, encoder, decoder, variant='geo',
                 max_boundary=256, query_chunk=512, slices=32):
        super().__init__(hparams, encoder, decoder)
        if not isinstance(getattr(self, 'decoder', None), nn.Module):
            raise RuntimeError('GUNet en este fork no expone self.decoder; revisar models/GUNet.py')
        dim = int(hparams['decoder'][0])
        self.decoder = AttentionDecoder(self.decoder, dim, variant,
                                        max_boundary=max_boundary,
                                        query_chunk=query_chunk, slices=slices)

    def forward(self, data):
        self.decoder.context = data
        try:
            return super().forward(data)
        finally:
            self.decoder.context = None

    def load_original_gunet_weights(self, state):
        """Carga partes del GUNet antiguo sin transferir optimizador ni scheduler.

        El resto de la arquitectura debe tener pesos y formas identicas. Es
        warm start y NO equivale a una nueva corrida aleatoria comparable.
        """
        current = self.state_dict()
        mapped = {}
        for key, val in state.items():
            new_key = ('decoder.original_decoder.' + key[len('decoder.'):]
                       if key.startswith('decoder.') else key)
            if new_key not in current:
                raise RuntimeError('Peso original sin destino: ' + key)
            if tuple(current[new_key].shape) != tuple(val.shape):
                raise RuntimeError('Forma de peso incompatible: ' + key)
            mapped[new_key] = val
        missing = [k for k in current if k not in mapped]
        expected_new = ('decoder.geo.', 'decoder.geo_fuse.', 'decoder.physics.')
        if any(not k.startswith(expected_new) for k in missing):
            raise RuntimeError('Faltan pesos de la arquitectura base: ' + str(missing[:12]))
        self.load_state_dict(mapped, strict=False)
        return len(mapped), len(missing)
