import json

import pytest

from mri_segment import train


def test_steps_from_voxels():
    tr = {'steps_per_epoch': None, 'voxels_per_epoch': 200 * 8 * 96 ** 3,
          'batch_size': 2, 'crop': [128, 128, 128]}
    assert train.steps_per_epoch(tr) == round(200 * 8 * 96 ** 3 / (2 * 128 ** 3))   # 338
    with pytest.raises(ValueError):
        train.steps_per_epoch({**tr, 'steps_per_epoch': 10})


def test_unknown_setting_refused():
    with pytest.raises(KeyError):
        train.load_config({'name': 'x', 'data': {'local': 'a', 'split': 'b'}, 'trainig': {}})


def test_tiny_run_end_to_end(local, tmp_path):
    cfg = {'name': 'tiny', 'output': str(tmp_path / 'runs'),
           'data': {'local': str(local), 'split': str(tmp_path / 'split.json')},
           'model': {'depth': 3, 'base_filters': 4},
           'training': {'crop': [32, 32, 32], 'batch_size': 2, 'steps_per_epoch': 2, 'epochs': 2,
                        'val_crop': [32, 32, 32], 'val_batches': 2, 'mixed_precision': False,
                        'xla': False},
           'evaluate': {'crop': [32, 32, 32], 'margin': 4}}
    out = train.run(cfg, seed=1)
    assert (out / 'best.keras').exists() and (out / 'log.csv').exists()
    log = (out / 'log.csv').read_text()
    assert 'val_mean_region_dice' in log and 'val_dice_ET' in log
    scores = json.loads((out / 'test_scores.json').read_text())
    assert set(scores['subjects']) == {'S2', 'S3'}
    assert scores['summary']['regions']['ET']['hd95']['n'] <= 2
    out2 = train.run(cfg, seed=1)          # finished run: resumes, trains nothing, rescored
    assert out2 == out
