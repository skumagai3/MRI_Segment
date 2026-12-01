import numpy as np
from keras import layers

from mri_segment.models import InstanceNorm, build, load_model


def test_batch_norm_model_is_deepvoids():
    m = build({'depth': 3, 'base_filters': 4})
    assert sum(isinstance(l, layers.BatchNormalization) for l in m.layers) == 10


def test_instance_norm_swaps_every_batch_norm():
    m = build({'depth': 3, 'base_filters': 4, 'norm': 'instance'})
    assert not any(isinstance(l, layers.BatchNormalization) for l in m.layers)
    assert sum(isinstance(l, InstanceNorm) for l in m.layers) == 10
    x = np.random.default_rng(0).normal(size=(1, 16, 32, 16, 4)).astype('float32')
    alone = np.asarray(m(x, training=True))
    together = np.asarray(m(np.concatenate([x, 3 * x + 1]), training=True))[:1]
    np.testing.assert_allclose(alone, together, atol=1e-5)     # no dependence on the batch


def test_instance_norm_with_deep_supervision_and_reload(tmp_path):
    m = build({'depth': 3, 'base_filters': 4, 'norm': 'instance', 'deep_supervision': True})
    assert len(m.outputs) == 3
    m.save(tmp_path / 'm.keras')
    r = load_model(tmp_path / 'm.keras')
    x = np.ones((1, 16, 16, 16, 4), 'float32')
    np.testing.assert_allclose(np.asarray(m(x)[0]), np.asarray(r(x)[0]), atol=1e-6)
