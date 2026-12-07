import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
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


def _events(folder):
    '''{(tag, step)} of every summary in the TensorBoard event files under ``folder``.'''
    import tensorflow as tf
    found = set()
    for f in Path(folder).rglob('events.out.tfevents*'):
        for e in tf.compat.v1.train.summary_iterator(str(f)):
            found |= {(v.tag, e.step) for v in e.summary.value}
    return found


def test_tiny_run_end_to_end(local, tmp_path):
    tb_local = Path(tempfile.gettempdir()) / 'mri_segment_tensorboard' / 'tiny_seed1'
    shutil.rmtree(tb_local, ignore_errors=True)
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
    assert 'epoch_seconds' in log.splitlines()[0]
    scores = json.loads((out / 'test_scores.json').read_text())
    assert set(scores['subjects']) == {'S2', 'S3'}
    assert scores['summary']['regions']['ET']['hd95']['n'] <= 2
    assert scores['summary']['regions']['WT']['hd95_legacy']['n'] == 2
    assert 'lesion_wise' in scores['summary']
    with np.load(out / 'predictions' / 'test' / 'S2.npz') as f:
        assert f['labels'].dtype == np.uint8 and 'softmax' not in f
    out2 = train.run(cfg, seed=1)          # finished run: resumes, trains nothing, rescored
    assert out2 == out
    # rescoring from the saved predictions gives the same scores without the model
    (out / 'best.keras').rename(out / 'moved.keras')
    again = train.rescore_run(out)
    assert json.dumps(again['subjects']) == json.dumps(scores['subjects'])
    (out / 'moved.keras').rename(out / 'best.keras')
    # softmax outputs: labels saved without them are predicted again
    s = train.evaluate_run(out, limit=1, save_softmax=True)
    assert list(s['subjects']) == ['S2']
    with np.load(out / 'predictions' / 'test' / 'S2.npz') as f:
        assert f['softmax'].dtype == np.float16 and f['softmax'].shape == f['labels'].shape + (4,)
        # labels are the argmax of the float32 outputs; float16 rounding can only tie them
        q = f['softmax'].astype(np.float32)
        chosen = np.take_along_axis(q, f['labels'][..., None].astype(int), -1)[..., 0]
        assert np.all(q.max(-1) - chosen <= 1e-3)
    # predicting only: nothing scored, predictions saved, rescore_run scores them
    shutil.rmtree(out / 'predictions')
    p = train.evaluate_run(out, score=False)
    assert p['predicted'] == 2 and 'subjects' not in p
    assert (out / 'predictions' / 'test' / 'S3.npz').exists()
    assert json.dumps(train.rescore_run(out)['subjects']) == json.dumps(scores['subjects'])
    with pytest.raises(ValueError):
        train.evaluate_run(out, score=False, save_predictions=False)
    events = _events(out / 'tensorboard' / 'validation')
    assert {('epoch_mean_region_dice', 0), ('epoch_mean_region_dice', 1)} <= events
    assert ('validation slice: FLAIR, truth, prediction', 1) in events
    assert ('epoch_loss', 1) in _events(out / 'tensorboard' / 'train')
    # resumed without TensorBoard logs: earlier epochs come back from log.csv
    shutil.rmtree(out / 'tensorboard')
    shutil.rmtree(tb_local)
    cfg['training']['epochs'] = 3
    train.run(cfg, seed=1)
    steps = {s for t, s in _events(out / 'tensorboard' / 'validation') if t == 'epoch_mean_region_dice'}
    assert steps == {0, 1, 2}


def test_slice_with_most_tumor():
    from mri_segment.callbacks import slice_with_most_tumor
    y = np.zeros((2, 8, 8, 8), np.uint8)
    y[1, :3, :3, 5] = 2
    y[0, 0, 0, 1] = 1
    x = np.zeros((2, 8, 8, 8, 4), np.float32)
    assert slice_with_most_tumor([(x, y[:1] * 0), (x, y)]) == (1, 1, 5)
