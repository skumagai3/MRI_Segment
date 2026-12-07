import json

import nibabel as nib
import numpy as np
import pytest

from mri_segment import brats21, msd, nnunet_export as nx


@pytest.fixture
def cache(tmp_path):
    from conftest import fake_case
    folder = tmp_path / 'cache'
    folder.mkdir()
    for i in range(6):
        c = fake_case((20, 24, 18), i)
        c['shape'] = np.array([30, 32, 26])                  # the original grid
        c['box'] = np.array([[4, 24], [3, 27], [5, 23]])     # where the crop sits in it
        c['affine'] = np.diag([1.0, 1.0, 1.0, 1.0])
        msd.save_case(c, folder / f'BraTS2021_{i:05d}.npz')
    return folder


def cases():
    return [f'BraTS2021_{i:05d}' for i in range(6)]


def test_export(cache, tmp_path):
    out = nx.export_dataset(cache, tmp_path / 'raw', cases())
    assert out.name == 'Dataset137_BraTS2021'
    info = json.loads((out / 'dataset.json').read_text())
    assert info['numTraining'] == 6 and info['regions_class_order'] == [1, 2, 3]
    assert info['channel_names'] == {'0': 'FLAIR', '1': 'T1w', '2': 'T1gd', '3': 'T2w'}
    c = msd.load_case(cache / 'BraTS2021_00002.npz')
    y = np.asarray(nib.load(out / 'labelsTr' / 'BraTS2021_00002.nii.gz').dataobj)
    assert y.shape == (30, 32, 26) and np.array_equal(y[4:24, 3:27, 5:23], c['labels'])
    assert (y > 0).sum() == (c['labels'] > 0).sum()
    for k in range(4):
        x = np.asarray(nib.load(out / 'imagesTr' / f'BraTS2021_00002_{k:04d}.nii.gz').dataobj)
        assert np.array_equal(x[4:24, 3:27, 5:23], c['image'][..., k]) and x[:4].max() == 0
    assert nx.export_dataset(cache, tmp_path / 'raw', cases()) == out      # skips what is there


def test_export_parallel(cache, tmp_path):
    serial = nx.export_dataset(cache, tmp_path / 'serial', cases())
    parallel = nx.export_dataset(cache, tmp_path / 'parallel', cases(), workers=2)
    for name in ('BraTS2021_00003.nii.gz', 'BraTS2021_00005.nii.gz'):
        a = np.asarray(nib.load(serial / 'labelsTr' / name).dataobj)
        b = np.asarray(nib.load(parallel / 'labelsTr' / name).dataobj)
        assert np.array_equal(a, b)
    assert len(list((parallel / 'imagesTr').glob('*.nii.gz'))) == 4 * len(cases())


def test_smoke_subset(tmp_path):
    full = tmp_path / 'pre' / nx.DATASET_NAME
    data = full / 'nnUNetPlans_3d_fullres'
    data.mkdir(parents=True)
    for name in ('nnUNetPlans.json', 'dataset.json', 'dataset_fingerprint.json'):
        (full / name).write_text('{}')
    (full / 'splits_final.json').write_text('[]')
    ids = ['BraTS-GLI-00097-000', 'BraTS-GLI-00097-001', 'BraTS-GLI-00098-000']
    for c in ids:
        for suffix in ('.b2nd', '_seg.b2nd', '.pkl'):
            (data / f'{c}{suffix}').write_text(c)
    assert nx.preprocessed_cases(data) == ids
    out = nx.smoke_subset(tmp_path / 'pre', tmp_path / 'smoke', ['BraTS-GLI-00097-000'], ['BraTS-GLI-00098-000'])
    assert sorted(p.name for p in (out / 'nnUNetPlans_3d_fullres').iterdir()) == sorted(
        f'{c}{s}' for c in ('BraTS-GLI-00097-000', 'BraTS-GLI-00098-000') for s in ('.b2nd', '_seg.b2nd', '.pkl'))
    assert json.loads((out / 'splits_final.json').read_text()) == [
        {'train': ['BraTS-GLI-00097-000'], 'val': ['BraTS-GLI-00098-000']}]
    assert (out / 'nnUNetPlans.json').exists() and json.loads((full / 'splits_final.json').read_text()) == []
    assert nx.folder_size(out) > 0
    with pytest.raises(ValueError, match='not in'):
        nx.smoke_subset(tmp_path / 'pre', tmp_path / 'smoke2', ['BraTS-GLI-00099-000'], [])


def test_splits(cache, tmp_path):
    brats21.save_folds(cache / 'folds.json', cases())
    pre = tmp_path / 'pre'
    data = pre / nx.DATASET_NAME / 'nnUNetPlans_3d_fullres'
    data.mkdir(parents=True)
    for c in cases():
        (data / f'{c}.b2nd').touch()
        (data / f'{c}_seg.b2nd').touch()
        (data / f'{c}.pkl').touch()
    path = nx.write_splits(cache / 'folds.json', pre)
    splits = json.loads(path.read_text())
    assert splits == [{'train': f['train'], 'val': f['val']} for f in msd.nnunet_folds(cases())]
    assert nx.write_splits(cache / 'folds.json', pre) == path
    (data / 'BraTS2021_00099.b2nd').touch()
    (data / 'BraTS2021_00099.pkl').touch()
    with pytest.raises(ValueError, match='differ'):
        nx.write_splits(cache / 'folds.json', pre)


def test_epoch_times(tmp_path):
    (tmp_path / 'training_log_2026_12_6_10_00_00.txt').write_text(
        '2026-12-06 10:01:00.1: Epoch 0\n2026-12-06 10:03:00.2: Epoch time: 120.5 s\n'
        '2026-12-06 10:05:00.3: Epoch time: 119.25 s\n')
    assert nx.epoch_times(tmp_path) == [120.5, 119.25]


def test_score_fold(cache, tmp_path):
    preds = tmp_path / 'preds'
    preds.mkdir()
    for case in cases()[:2]:
        c = msd.load_case(cache / f'{case}.npz')
        y = nx.uncrop(c)[1]
        if case.endswith('1'):
            y[0, 0, 0] = 1                      # a false positive outside the brain box
        nib.save(nib.Nifti1Image(y, np.eye(4)), preds / f'{case}.nii.gz')
    r = nx.score_fold(preds, cache, cases()[:2], out=tmp_path / 'scores.json')
    for case in cases()[:2]:
        for region in ('WT', 'TC', 'ET'):
            assert r['per_case'][case][region]['dice'] == 1.0 and r['per_case'][case][region]['hd95'] == 0.0
    assert r['predicted_outside_box'] == {'BraTS2021_00000': 0, 'BraTS2021_00001': 1}
    assert nx.score_fold(preds, cache, [], out=tmp_path / 'scores.json') == json.loads(
        (tmp_path / 'scores.json').read_text())
