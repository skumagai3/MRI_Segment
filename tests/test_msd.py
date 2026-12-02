import json

import numpy as np

from mri_segment import msd


def test_channel_stats_ignore_zeros():
    x = np.zeros((4, 4, 4, 2), np.int16)
    x[..., 0] = 10
    x[:2, ..., 0] = 0            # half of channel 0 missing
    x[..., 1] = np.arange(64).reshape(4, 4, 4)
    s = msd.channel_stats(x)
    assert s['mean'][0] == 10 and s['std'][0] == 1.0      # constant channel: std falls back to 1
    assert np.isclose(s['mean'][1], np.arange(1, 64).mean())


def test_to_local(local):
    stats = json.loads((local / 'stats.json').read_text())
    assert set(stats) == {'S1', 'S2', 'S3'}
    image = np.load(local / 'S1_image.npy', mmap_mode='r')
    labels = np.load(local / 'S1_labels.npy')
    assert image.shape == (40, 52, 36, 4) and image.dtype == np.int16 and labels.shape == (40, 52, 36)
    with np.load(local / 'S1_tumor.npz') as f:
        assert sorted(f.files) == ['label1', 'label2', 'label3']
        for k in f.files:
            assert (labels[tuple(f[k].T)] == int(k[5:])).all()
    with np.load(local / 'S3_tumor.npz') as f:
        assert f.files == []


def test_case_groups(tmp_path):
    from conftest import fake_case
    a = fake_case((20, 20, 20), 0)
    b = dict(a, image=(a['image'] * 2).astype(np.int16))        # same scan, rescaled
    c = fake_case((20, 20, 20), 1)
    c['image'][3, 3, 3] = 0                                     # a different mask
    d = dict(c, image=c['image'].copy())
    ch = d['image'][..., 1]
    d['image'][..., 1] = np.where((ch > 0) & (ch < 500), 1, ch)       # same mask, other images
    for name, case in zip('abcd', (a, b, c, d)):
        msd.save_case(case, tmp_path / f'{name}.npz')
    groups = msd.case_groups(tmp_path, list('abcd'))
    assert groups == [['a', 'b'], ['c', 'd']]
    assert (tmp_path / 'signatures.json').exists()


def test_grouped_split_keeps_groups_together():
    cases = [f'C{i:03d}' for i in range(200)]
    groups = [cases[i:i + k] for i, k in zip(range(0, 120, 12), (2, 3, 5, 8, 2, 2, 4, 6, 10, 2))]
    split = msd.subject_split(cases, seed=3, groups=groups)
    where = {c: k for k, v in split.items() for c in v}
    assert sorted(where) == cases
    assert all(len({where[c] for c in g}) == 1 for g in groups)
    assert abs(len(split['test']) - 30) <= 10 and abs(len(split['val']) - 30) <= 10
    assert msd.subject_split(cases, seed=3) == msd.subject_split(cases, seed=3, groups=None)


def test_save_split_versions(tmp_path):
    path = tmp_path / 'split.json'
    old = {'train': ['a'], 'val': ['b'], 'test': ['c']}
    path.write_text(json.dumps({'seed': 12, 'fractions': [0.7, 0.15, 0.15], 'subjects': old}))
    new = {'train': ['b'], 'val': ['a'], 'test': ['c']}
    saved = msd.save_split(path, new, 12, (0.7, 0.15, 0.15))           # version 1 file: replaced
    assert saved['version'] == msd.SPLIT_VERSION and saved['subjects'] == new
    assert json.loads((tmp_path / 'split_v1.json').read_text())['subjects'] == old
    assert msd.save_split(path, new, 12, (0.7, 0.15, 0.15))['subjects'] == new   # same: kept
    import pytest
    with pytest.raises(ValueError):                                     # same version, different
        msd.save_split(path, old, 12, (0.7, 0.15, 0.15))
    path.write_text(json.dumps({'version': msd.SPLIT_VERSION + 1, 'subjects': new}))
    with pytest.raises(ValueError):                                     # newer version
        msd.save_split(path, new, 12, (0.7, 0.15, 0.15))


def test_open_npz_reads_like_np_load(tmp_path):
    a = np.arange(24, dtype=np.int16).reshape(2, 3, 4)
    np.savez_compressed(tmp_path / 'c.npz', image=a, shape=np.array(a.shape))
    with msd.open_npz(tmp_path / 'c.npz') as f:
        assert np.array_equal(f['image'], a)
    assert np.array_equal(msd.load_case(tmp_path / 'c.npz')['shape'], a.shape)


def test_nnunet_folds_match_kfold():
    cases = [f'BRATS_{i:03d}' for i in range(484, 0, -1)]
    folds = msd.nnunet_folds(cases)
    assert [len(f['val']) for f in folds] == [97, 97, 97, 97, 96]
    assert sorted(sum((f['val'] for f in folds), [])) == sorted(cases)
    for f in folds:
        assert sorted(f['train'] + f['val']) == sorted(cases)
    try:
        from sklearn.model_selection import KFold
    except ImportError:
        return
    keys = np.sort(cases)
    for f, (tr, va) in zip(folds, KFold(5, shuffle=True, random_state=12345).split(keys)):
        assert f['train'] == keys[tr].tolist() and f['val'] == keys[va].tolist()


def test_save_nnunet_fold(tmp_path):
    cases = [f'BRATS_{i:03d}' for i in range(1, 21)]
    split = msd.save_nnunet_fold(tmp_path / 'fold.json', cases, 2)
    assert split['test'] == split['val'] and not set(split['val']) & set(split['train'])
    assert json.loads((tmp_path / 'fold.json').read_text())['subjects'] == split
