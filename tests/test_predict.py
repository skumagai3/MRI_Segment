import numpy as np
import pytest

from mri_segment.predict import predict_subject, tiles, uncrop


def one_hot_of_channel_sign(batch):
    '''A stand-in "model": class 1 where channel 0 > 0, else class 0. Purely local,
    so tiling must reproduce it exactly.'''
    p = np.zeros((*batch.shape[:4], 4), np.float32)
    pos = batch[..., 0] > 0
    p[..., 1], p[..., 0] = pos, ~pos
    return p


@pytest.mark.parametrize('shape', [(37, 50, 29), (64, 64, 64), (130, 17, 33)])
@pytest.mark.parametrize('tta', ['none', 'flips'])
def test_tiling_reproduces_a_local_function(shape, tta):
    x = np.random.default_rng(0).normal(size=(*shape, 4)).astype(np.float32)
    p = predict_subject(one_hot_of_channel_sign, x, crop=(32, 48, 32), margin=8, batch_size=3,
                        tta=tta)
    assert p.shape == (*shape, 4)
    np.testing.assert_array_equal(p.argmax(-1), (x[..., 0] > 0).astype(int))


def test_crop_must_divide():
    with pytest.raises(ValueError):
        predict_subject(one_hot_of_channel_sign, np.zeros((20, 20, 20, 4)), crop=40)


def test_tiles_cover():
    for n in range(1, 200, 7):
        k, lo, hi = tiles(n, 64, 16)
        assert lo == 16 and k * 32 >= n and k * 32 + 32 == n + lo + hi


def test_uncrop():
    a = np.ones((2, 3, 4), np.uint8)
    full = uncrop(a, np.array([[1, 3], [0, 3], [5, 9]]), (5, 5, 10))
    assert full.sum() == 24 and full[1:3, 0:3, 5:9].all()
