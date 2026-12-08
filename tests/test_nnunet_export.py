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


def fake_preprocessed(root, ids):
    full = root / nx.DATASET_NAME
    data = full / nx.DATA_FOLDER
    data.mkdir(parents=True)
    (full / 'gt_segmentations').mkdir()
    for name in ('nnUNetPlans.json', 'dataset.json', 'splits_final.json'):
        (full / name).write_text(name)
    for c in ids:
        for suffix in ('.b2nd', '_seg.b2nd', '.pkl'):
            (data / f'{c}{suffix}').write_text(c + suffix)
        (full / 'gt_segmentations' / f'{c}.nii.gz').write_text(c)
    return full


def test_pack_and_unpack(tmp_path):
    ids = [f'BraTS-GLI-{i:05d}-000' for i in range(7)] + ['BraTS-GLI-00003-001']
    full = fake_preprocessed(tmp_path / 'drive', ids)
    assert nx.preprocessed_cases(full / nx.DATA_FOLDER) == sorted(ids)
    m = nx.pack_shards(tmp_path / 'drive', ids, ids[:2], tmp_path / 'staging', cases_per_shard=3, workers=4)
    assert list(m['files']) == ['meta.tar', 'smoke.tar', 'part_00.tar', 'part_01.tar', 'part_02.tar']
    assert m['files']['part_02.tar']['cases'] == ids[6:]
    assert not (tmp_path / 'staging').exists() and not list((full / nx.SHARDS).glob('*.part'))
    # an interrupted run continues: a missing tar is written again, the others are kept
    before = (full / nx.SHARDS / 'part_00.tar').stat().st_mtime_ns
    (full / nx.SHARDS / 'part_01.tar').unlink()
    nx.pack_shards(tmp_path / 'drive', ids, ids[:2], tmp_path / 'staging', cases_per_shard=3)
    assert (full / nx.SHARDS / 'part_00.tar').stat().st_mtime_ns == before
    # the smoke files: plans and two cases, no reference labels
    rate = nx.unpack_shards(tmp_path / 'drive', tmp_path / 'smoke', ['meta.tar', 'smoke.tar'])
    out = tmp_path / 'smoke' / nx.DATASET_NAME
    assert rate > 0 and (out / 'nnUNetPlans.json').read_text() == 'nnUNetPlans.json'
    assert nx.preprocessed_cases(out / nx.DATA_FOLDER) == sorted(ids[:2])
    assert not (out / 'gt_segmentations').exists() and not list((tmp_path / 'smoke').glob('_tars*'))
    # the full set: the same files as on Drive
    nx.unpack_shards(tmp_path / 'drive', tmp_path / 'local', ['meta.tar'] + [n for n in m['files'] if n.startswith('part_')])
    local = tmp_path / 'local' / nx.DATASET_NAME
    drive_files = sorted(str(p.relative_to(full)) for p in full.rglob('*') if p.is_file() and nx.SHARDS not in p.parts)
    local_files = sorted(str(p.relative_to(local)) for p in local.rglob('*') if p.is_file())
    assert local_files == drive_files
    assert (local / nx.DATA_FOLDER / f'{ids[7]}_seg.b2nd').read_text() == f'{ids[7]}_seg.b2nd'
    (full / nx.DATA_FOLDER / f'{ids[0]}.pkl').unlink()
    with pytest.raises(FileNotFoundError):
        nx.case_files(full, ids[0])


def test_trainer_script_with_nnunet(tmp_path):
    # nnU-Net's own call, on the CPU: needs nnunetv2 (and torch) installed, so skipped otherwise
    pytest.importorskip('nnunetv2')
    import os
    import subprocess
    import sys
    from conftest import fake_case
    cache = tmp_path / 'cache'
    cache.mkdir()
    ids = [f'BraTS2021_{i:05d}' for i in range(5)]
    for i, c in enumerate(ids):
        case = fake_case((24, 24, 20), i)
        case['shape'] = np.array([30, 32, 26])
        case['box'] = np.array([[3, 27], [4, 28], [3, 23]])
        case['affine'] = np.eye(4)
        msd.save_case(case, cache / f'{c}.npz')
    nx.export_dataset(cache, tmp_path / 'raw', ids)
    env = {**os.environ, 'nnUNet_raw': str(tmp_path / 'raw'), 'nnUNet_preprocessed': str(tmp_path / 'pre'),
           'nnUNet_results': str(tmp_path / 'results')}
    subprocess.run(['nnUNetv2_plan_and_preprocess', '-d', str(nx.DATASET_ID), '-c', '3d_fullres', '-np', '1'],
                   env=env, check=True, capture_output=True)
    code = nx.trainer_script('nnUNetTrainer_5epochs', 'nnUNetPlans', '3d_fullres', 0, 'cpu', train=False)
    r = subprocess.run([sys.executable, '-c', code], env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    assert 'built and initialized nnUNetTrainer_5epochs' in r.stdout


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


def test_export_images(cache, tmp_path):
    images = nx.export_images(cache, tmp_path / 'imagesTs', cases()[:3], workers=2)
    assert len(list(images.glob('*.nii.gz'))) == 12 and not (tmp_path / 'labelsTr').exists()
    c = msd.load_case(cache / 'BraTS2021_00001.npz')
    x = nib.load(images / 'BraTS2021_00001_0002.nii.gz')
    assert np.array_equal(np.asarray(x.dataobj)[4:24, 3:27, 5:23], c['image'][..., 2])
    assert np.allclose(x.affine, c['affine'])
    nx.export_images(cache, images, cases()[:4])                 # only the fourth is written
    assert len(list(images.glob('*.nii.gz'))) == 16
    cmd = nx.predict_command(images, tmp_path / 'out', 'nnUNetTrainer_250epochs', 'nnUNetPlans', '3d_fullres', 0)
    assert cmd[0] == 'nnUNetv2_predict' and cmd[cmd.index('-d') + 1] == '137' and cmd[cmd.index('-f') + 1] == '0'
    assert '--continue_prediction' in cmd and cmd[cmd.index('-device') + 1] == 'cuda'
