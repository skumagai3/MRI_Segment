'''The network: DeepVoid's 3D U-Net, with batch or instance normalization.

The U-Net is ``deepvoid.models.unet3d``, used unchanged. It normalizes after
every convolution with batch normalization, which takes the mean and
standard deviation of each feature over the whole batch (all crops, all
voxels). With small batches those statistics are noisy, which is why
nnU-Net uses instance normalization instead (arXiv:1904.08128, p. 16):
the same operation, but with the statistics taken over the voxels of each
crop separately, so a crop's output does not depend on the other crops in
its batch, and training and prediction normalize the same way.

``norm='instance'`` builds DeepVoid's network and replaces each of its
BatchNormalization layers with a GroupNormalization layer that has one group
per channel, which is instance normalization. Everything else (layers,
names, sizes) stays as DeepVoid builds it, so ``deepvoid.models.copy_weights``
still matches layers by name. Requires TensorFlow / Keras 3.
'''

from __future__ import annotations

import keras
from keras import layers

from deepvoid.models import load_model as _dv_load_model
from deepvoid.models import unet3d

NORMS = ('batch', 'instance', 'none')


@keras.saving.register_keras_serializable(package='mri_segment')
class InstanceNorm(layers.GroupNormalization):
    '''Instance normalization: GroupNormalization with one group per channel.

    Keras passes a ``mask`` argument when it rebuilds a model layer by layer,
    which GroupNormalization does not accept; this subclass takes and ignores it.
    '''

    def __init__(self, groups=-1, **kwargs):
        super().__init__(groups=groups, **kwargs)

    def call(self, inputs, mask=None):
        return super().call(inputs)


def to_instance_norm(model: keras.Model) -> keras.Model:
    '''A copy of ``model`` with every BatchNormalization replaced by InstanceNorm.

    The copy has freshly initialized weights. The new layers are named after
    the ones they replace, with ``_bn`` changed to ``_in``.
    '''
    def swap(layer):
        if isinstance(layer, layers.BatchNormalization):
            return InstanceNorm(name=layer.name.replace('_bn', '_in'))
        return layer.__class__.from_config(layer.get_config())

    return keras.models.clone_model(model, clone_function=swap)


def build(cfg: dict, in_channels: int = 4, n_classes: int = 4) -> keras.Model:
    '''Build the network from a config's ``model`` section.

    ``cfg['norm']`` is ``'batch'`` (DeepVoid's network as it is), ``'instance'``
    or ``'none'`` (no normalization layers). The other keys go to
    ``deepvoid.models.unet3d``: depth, base_filters, bn_momentum, dropout,
    deep_supervision.
    '''
    cfg = dict(cfg)
    norm = cfg.pop('norm', 'batch')
    if norm not in NORMS:
        raise ValueError(f'model.norm must be one of {NORMS}, not {norm!r}')
    model = unet3d(**cfg, batch_norm=norm != 'none', in_channels=in_channels,
                   n_classes=n_classes)
    if norm == 'instance':
        model = to_instance_norm(model)
    return model


def load_model(path, compile: bool = False) -> keras.Model:
    '''Load a saved model, including ones with instance normalization.

    Importing this module registers ``InstanceNorm`` with Keras; DeepVoid's
    ``load_model`` registers its losses.
    '''
    return _dv_load_model(path, compile=compile)
