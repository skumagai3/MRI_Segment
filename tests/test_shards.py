import json

import numpy as np

from mri_segment import msd, shards

from conftest import fake_case


def test_arrays_from_cache(tmp_path):
    cache = tmp_path / 'cache'
    cache.mkdir()
    for i, c in enumerate(['A', 'B', 'C']):
        msd.save_case(fake_case((30, 32, 28), i), cache / f'{c}.npz')
    arrays = tmp_path / 'arrays'
    shards.arrays_from_cache(cache, arrays, tmp_path / 'chunk', ['A', 'B'], chunk=1)
    assert sorted(json.loads((arrays / 'stats.json').read_text())) == ['A', 'B']
    assert not (tmp_path / 'chunk').exists()                  # each chunk deleted after use
    labels = np.load(arrays / 'A_labels.npy')
    np.testing.assert_array_equal(labels, msd.load_case(cache / 'A.npz')['labels'])
    shards.arrays_from_cache(cache, arrays, tmp_path / 'chunk', ['A', 'B', 'C'])
    assert sorted(json.loads((arrays / 'stats.json').read_text())) == ['A', 'B', 'C']
