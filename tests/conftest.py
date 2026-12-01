'''Synthetic subjects for the tests: no real data is needed.'''

import json

import numpy as np
import pytest

from mri_segment import msd


def fake_case(shape, seed, tumour=True):
    '''A box-shaped "brain" with integer intensities and a cubic "tumour".'''
    rng = np.random.default_rng(seed)
    image = np.zeros((*shape, 4), np.int16)
    image[2:-2, 2:-2, 2:-2] = rng.integers(50, 1000, size=(shape[0] - 4, shape[1] - 4,
                                                            shape[2] - 4, 4))
    labels = np.zeros(shape, np.uint8)
    if tumour:
        c = np.array(shape) // 2
        labels[c[0] - 6:c[0] + 6, c[1] - 6:c[1] + 6, c[2] - 6:c[2] + 6] = 1
        labels[c[0] - 4:c[0] + 4, c[1] - 4:c[1] + 4, c[2] - 4:c[2] + 4] = 2
        labels[c[0] - 2:c[0] + 2, c[1] - 2:c[1] + 2, c[2] - 2:c[2] + 2] = 3
    return {'image': image, 'labels': labels, 'affine': np.eye(4),
            'shape': np.array(shape), 'box': np.array([[0, s] for s in shape])}


@pytest.fixture
def local(tmp_path):
    '''A cache of 3 synthetic subjects of different shapes, unpacked with to_local.'''
    cache = tmp_path / 'cache'
    cache.mkdir()
    cases = {'S1': (40, 52, 36), 'S2': (60, 44, 50), 'S3': (36, 36, 36)}
    for i, (case, shape) in enumerate(cases.items()):
        msd.save_case(fake_case(shape, i, tumour=case != 'S3'), cache / f'{case}.npz')
    out = msd.to_local(cache, tmp_path / 'local', list(cases))
    subjects = {'train': ['S1', 'S2'], 'val': ['S3', 'S1'], 'test': ['S2', 'S3']}
    (tmp_path / 'split.json').write_text(json.dumps({'seed': 0, 'subjects': subjects}))
    return out
