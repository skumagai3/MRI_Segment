'''Train one run, then score it on the test subjects.

    from mri_segment import train
    out = train.run({'name': 'crop96_b8_bn', 'output': '/content/drive/MyDrive/MRI_Segment/runs',
                     'data': {'local': '/content/msd_local', 'split': '.../split.json'}}, seed=1)

The structure follows ``deepvoid.train.run``, with DeepVoid's pieces used
as they are: ``config.merge`` (defaults, refusing unknown settings),
``unet3d``, ``losses.DiceSCCE``, ``callbacks.EMA`` and ``callbacks.RunState``
(checkpoints, early stopping, ``log.csv``, resuming after a disconnect).
DeepVoid's ``run`` itself cuts training crops from one labelled box, so it
cannot be called here.

Each run gets its own folder, ``<output>/<name>`` (``<name>_seed<n>`` with
a seed), holding:

- ``config.yaml``: every setting used, defaults included
- ``log.csv``: one row per epoch, rewritten in full each epoch
- ``best.keras``: the model at the best validation score (averaged weights)
- ``last.keras``, ``ema.npz``, ``state.json``: what a resumed run needs
- ``tensorboard/``: losses, validation scores and a validation slice per
  epoch, written on local disk and copied here after each epoch
- ``test_scores.json``: per-label, per-region and lesion-wise scores for
  each test subject, and their mean and median
- ``predictions/test/``: each test subject's predicted labels, and with
  ``evaluate.save_softmax`` its softmax outputs (see :func:`evaluate_run`)

Running the same config again continues an interrupted run from its last
completed epoch. Requires TensorFlow.

Training length. ``training.steps_per_epoch`` sets the number of batches
per epoch directly. Alternatively ``training.voxels_per_epoch`` sets how
many voxels pass through the network per epoch, and the number of batches
is worked out from the crop and batch size, so runs with different crops can
be given the same amount of data. Exactly one of the two is set.
'''

from __future__ import annotations

import json
import shutil
import tempfile
import time
from pathlib import Path

import keras
import numpy as np

from deepvoid.callbacks import EMA, RunState, read_log
from deepvoid.config import merge, save_config
from deepvoid.losses import DeepSupervisionLoss, DiceSCCE, deep_supervision_weights
from deepvoid.models import main_output

from .callbacks import ETA, MRIValidation, backfill_tensorboard
from .metrics import IMAGE_VOXELS, label_scores, lesion_wise_scores, region_scores
from .models import build, load_model
from .msd import _eta
from .predict import predict_subject
from .sampler import CropSampler, fixed_batches, load_subjects, standardize

DEFAULTS = {
    'name': None,
    'output': 'runs',
    'seed': 12,
    'data': {
        'local': None,          # folder written by msd.to_local
        'split': None,          # split.json written by notebook 01
    },
    'model': {'depth': 5, 'base_filters': 16, 'norm': 'batch', 'bn_momentum': 0.99,
              'dropout': 0.0, 'deep_supervision': False},
    'training': {
        'crop': [96, 96, 96],
        'batch_size': 8,
        'steps_per_epoch': 200,
        'voxels_per_epoch': None,
        'epochs': 80,
        'tumor_fraction': 1 / 3,
        'spatial': 'flips',
        'intensity': False,
        'workers': 4,           # threads building training batches on the CPU
        'val_crop': [128, 128, 128],
        'val_batch_size': 2,
        'val_batches': 24,
        'optimizer': {'learning_rate': 1.0e-3, 'weight_decay': 1.0e-4, 'clipnorm': 1.0},
        'schedule': {'warmup_epochs': 3, 'min_lr_ratio': 0.01},
        'ema': 0.999,
        'loss': {'dice_weight': 1.0},
        'early_stopping': {'monitor': 'val_mean_region_dice', 'patience': 15, 'min_delta': 0.002},
        'mixed_precision': True,
        'xla': True,
        'resume': True,
    },
    'evaluate': {'crop': [128, 128, 128], 'margin': 16, 'batch_size': 2, 'tta': 'none',
                 'empty': 'brats',              # values for empty regions, see metrics.py
                 'image_voxels': IMAGE_VOXELS,  # voxels of the uncropped image, for specificity
                 'save_predictions': True,      # labels per subject in <run>/predictions/
                 'save_softmax': False,         # also the softmax outputs (about 25 MB a subject)
                 'score': True},                # False: only predict and save; score later with rescore_run
}
SAVE_SETTINGS = ('save_predictions', 'save_softmax', 'score')   # evaluate settings that don't change scores


def load_config(cfg: dict) -> dict:
    cfg = merge(DEFAULTS, cfg)
    if not cfg['name'] or not cfg['data']['local'] or not cfg['data']['split']:
        raise ValueError('name, data.local and data.split must be set')
    return cfg


def read_split(path) -> dict:
    '''The subject lists from notebook 01's ``split.json``.'''
    saved = json.loads(Path(path).read_text())
    return saved['subjects'] if 'subjects' in saved else saved


def steps_per_epoch(tr: dict) -> int:
    '''Batches per epoch, from ``steps_per_epoch`` or ``voxels_per_epoch``.'''
    by_steps, by_voxels = tr['steps_per_epoch'], tr['voxels_per_epoch']
    if (by_steps is None) == (by_voxels is None):
        raise ValueError('set exactly one of training.steps_per_epoch and training.voxels_per_epoch')
    if by_steps is not None:
        return int(by_steps)
    return max(1, int(round(by_voxels / (tr['batch_size'] * int(np.prod(tr['crop']))))))


def run(config: dict, seed: int | None = None) -> Path:
    '''Train (or resume) one run, score it on the test subjects, return its folder.'''
    cfg = load_config(config)
    if seed is not None:
        cfg['seed'] = seed
        cfg['name'] = f"{cfg['name']}_seed{seed}"
    tr = cfg['training']
    out = Path(cfg['output']) / cfg['name']
    out.mkdir(parents=True, exist_ok=True)
    resuming = tr['resume'] and (out / 'state.json').exists() and (out / 'last.keras').exists()
    if resuming:
        _check_same_config(cfg, out / 'config.json')
        print(f'resuming {out}')
    elif (out / 'state.json').exists():
        raise FileExistsError(f'{out} already has a run; use a new name or resume: true')
    save_config(cfg, out / 'config.yaml')
    (out / 'config.json').write_text(json.dumps(cfg, indent=1))

    keras.utils.set_random_seed(cfg['seed'])
    if tr['mixed_precision']:
        keras.mixed_precision.set_global_policy('mixed_float16')

    split = read_split(cfg['data']['split'])
    depth = cfg['model']['depth']
    n_outputs = depth if cfg['model']['deep_supervision'] else 1
    steps = steps_per_epoch(tr)
    voxels = steps * tr['batch_size'] * int(np.prod(tr['crop']))
    print(f"{steps} batches of {tr['batch_size']} x {tuple(tr['crop'])} per epoch "
          f'({voxels / 1e6:.3g} million voxels)')
    train_data = CropSampler(load_subjects(cfg['data']['local'], split['train']), crop=tr['crop'],
                             batch_size=tr['batch_size'], steps_per_epoch=steps,
                             tumor_fraction=tr['tumor_fraction'], spatial=tr['spatial'],
                             intensity=tr['intensity'], seed=cfg['seed'],
                             label_copies=n_outputs, divisor=2 ** (depth - 1),
                             workers=tr['workers'], use_multiprocessing=False)
    # Fixed validation crops: the same for every run with the same seed and
    # validation settings, whatever the training crop.
    val_source = CropSampler(load_subjects(cfg['data']['local'], split['val']),
                             crop=tr['val_crop'], batch_size=tr['val_batch_size'],
                             steps_per_epoch=tr['val_batches'],
                             tumor_fraction=tr['tumor_fraction'], spatial='none',
                             seed=cfg['seed'] + 1, divisor=2 ** (depth - 1))
    val_batches = fixed_batches(val_source, tr['val_batches'])

    loss = DiceSCCE(None, dice_weight=tr['loss']['dice_weight'], n_classes=4)
    if resuming:
        model = load_model(out / 'last.keras', compile=True)
        optimizer = model.optimizer
    else:
        model = build(cfg['model'])
        optimizer = _optimizer(tr, steps)
    if n_outputs == 1:
        model.compile(optimizer=optimizer, loss=loss, metrics=['sparse_categorical_accuracy'],
                      jit_compile=tr['xla'])
    else:
        losses = [loss] + [DeepSupervisionLoss(2 ** level, n_classes=4)
                           for level in range(1, n_outputs)]
        model.compile(optimizer=optimizer, loss=losses,
                      loss_weights=deep_supervision_weights(n_outputs),
                      metrics=[['sparse_categorical_accuracy']] + [[]] * (n_outputs - 1),
                      jit_compile=tr['xla'])
    predictor = main_output(model)

    state = json.loads((out / 'state.json').read_text()) if resuming else {}
    first_epoch = state.get('epoch', -1) + 1
    es = tr['early_stopping']
    ema = EMA(tr['ema']) if tr['ema'] else None
    if ema and resuming and (out / 'ema.npz').exists():
        ema.load(out / 'ema.npz')
    # TensorBoard logs go to local disk and RunState copies them to the run
    # folder after each epoch, as in DeepVoid. A run resumed without them
    # gets its earlier epochs from log.csv.
    tb_local = Path(tempfile.gettempdir()) / 'mri_segment_tensorboard' / cfg['name']
    if resuming and not tb_local.exists():
        if (out / 'tensorboard').exists():
            shutil.copytree(out / 'tensorboard', tb_local)
        else:
            backfill_tensorboard(read_log(out / 'log.csv'), tb_local)
    callbacks = ([ema] if ema else []) + [
        MRIValidation(val_batches, ema, predictor=predictor, log_dir=tb_local),
        keras.callbacks.TensorBoard(str(tb_local), write_graph=False),
        ETA(tr['epochs']),      # before RunState, so log.csv gets each epoch's time
        RunState(out, train_data, monitor=es['monitor'], patience=es['patience'],
                 min_delta=es['min_delta'], ema=ema, tb_local=tb_local, state=state,
                 rows=read_log(out / 'log.csv'), best_model=predictor),
    ]
    if first_epoch < tr['epochs'] and state.get('wait', 0) < es['patience']:
        model.fit(train_data, epochs=tr['epochs'], initial_epoch=first_epoch,
                  callbacks=callbacks, verbose=2)
    else:
        print('training already finished')
    evaluate_run(out)
    return out


def evaluate_run(out: str | Path, subjects: str = 'test', limit: int | None = None,
                 **overrides) -> dict:
    '''Predict each subject of a split with ``best.keras`` and score it.

    Writes ``<subjects>_scores.json`` with per-label, per-region and
    lesion-wise scores for each subject, and the mean and median of each over
    subjects. Empty regions are scored by ``evaluate.empty`` (see
    ``metrics.py``); values still undefined (NaN) are left out of the mean
    and median, and the number of subjects used is recorded. Keyword
    arguments override the run's ``evaluate`` settings; results with
    overrides that change the scores go to files with them in their name.
    Settings added after a run was trained take their defaults.

    With ``evaluate.save_predictions``, each subject's prediction is saved
    as ``<run>/predictions/<subjects>/<case>.npz`` (compressed), on the
    brain's bounding box as the subject is stored (``msd.to_local``):

    - ``labels``: uint8 (X, Y, Z), the class with the largest softmax output;
    - ``softmax``: float16 (X, Y, Z, 4), with ``evaluate.save_softmax``; the
      network's softmax outputs, in the order of ``metrics.CLASS_NAMES``.
      With test-time augmentation they are the mean over the augmentations.

    The settings used are saved next to them in ``settings.json``. A subject
    that already has a saved prediction (with softmax outputs if they are
    asked for) is not predicted again, so an interrupted evaluation resumes.
    :func:`rescore_run` scores saved predictions without the model.

    ``limit`` predicts only the first ``limit`` subjects, to time a run
    before a long one; their predictions are saved but no scores file is
    written.

    With ``evaluate.score`` False, the subjects are only predicted and saved
    (``save_predictions`` must be on), and nothing is scored; scoring is CPU
    work that :func:`rescore_run` can do later on a runtime without a GPU.
    '''
    out = Path(out)
    cfg = json.loads((out / 'config.json').read_text())
    ev, suffix = _evaluate_settings(cfg, overrides)
    if not ev['score'] and not ev['save_predictions']:
        raise ValueError('evaluate.score is False, so save_predictions must be True')
    split = read_split(cfg['data']['split'])
    cases = split[subjects][:limit] if limit else split[subjects]
    folder = out / 'predictions' / f'{subjects}{suffix}'
    if ev['save_predictions'] or ev['save_softmax']:
        folder.mkdir(parents=True, exist_ok=True)
        (folder / 'settings.json').write_text(json.dumps(ev, indent=1))
    model = None
    per_subject = {}
    start = time.time()
    for i, s in enumerate(load_subjects(cfg['data']['local'], cases)):
        pred = _saved_labels(folder / f'{s.case}.npz', ev['save_softmax'])
        if pred is None:
            if model is None:
                model = main_output(load_model(out / 'best.keras'))
            x = standardize(np.asarray(s.image), s.mean, s.std)
            p = predict_subject(model.predict_on_batch, x, crop=ev['crop'], margin=ev['margin'],
                                batch_size=ev['batch_size'], tta=ev['tta'],
                                divisor=2 ** (cfg['model']['depth'] - 1))
            pred = p.argmax(-1).astype(np.uint8)
            if ev['save_predictions'] or ev['save_softmax']:
                arrays = {'labels': pred}
                if ev['save_softmax']:
                    arrays['softmax'] = p.astype(np.float16)
                np.savez_compressed(folder / f'{s.case}.npz', **arrays)
        if not ev['score']:
            print(f'{i + 1} of {len(cases)}: {s.case} predicted; {_eta(i + 1, len(cases), start)}', flush=True)
            continue
        per_subject[s.case] = _score_subject(pred, np.asarray(s.labels), ev)
        print(f"{i + 1} of {len(cases)}: {s.case} region Dice "
              + ', '.join(f"{r} {v['dice']:.3g}" for r, v in per_subject[s.case]['regions'].items())
              + f'; {_eta(i + 1, len(cases), start)}', flush=True)
    if not ev['score']:
        return {'settings': ev, 'predicted': len(cases), 'folder': str(folder)}
    result = {'settings': ev, 'summary': summarize(per_subject), 'subjects': per_subject}
    if not limit:
        (out / f'{subjects}_scores{suffix}.json').write_text(json.dumps(result, indent=1))
    return result


def rescore_run(out: str | Path, subjects: str = 'test', **overrides) -> dict:
    '''Score the predictions saved by :func:`evaluate_run` again, without the model.

    Uses the current ``metrics.py``, so scores added later can be computed
    for old runs on the CPU. The overrides pick the saved predictions as in
    :func:`evaluate_run` (only ``empty`` and ``image_voxels`` can differ from
    the settings they were saved with). Writes ``<subjects>_scores.json``
    as :func:`evaluate_run` does. Raises if any subject has no saved
    prediction.
    '''
    out = Path(out)
    cfg = json.loads((out / 'config.json').read_text())
    ev, suffix = _evaluate_settings(cfg, overrides)
    folder = out / 'predictions' / f'{subjects}{suffix}'
    cases = read_split(cfg['data']['split'])[subjects]
    missing = [c for c in cases if not (folder / f'{c}.npz').exists()]
    if missing:
        raise FileNotFoundError(f'{len(missing)} of {len(cases)} subjects have no saved '
                                f'prediction in {folder}, e.g. {missing[:3]}; run evaluate_run')
    per_subject = {}
    start = time.time()
    for i, s in enumerate(load_subjects(cfg['data']['local'], cases)):
        pred = _saved_labels(folder / f'{s.case}.npz', False)
        per_subject[s.case] = _score_subject(pred, np.asarray(s.labels), ev)
        if (i + 1) % 10 == 0 or i + 1 == len(cases):
            print(f'rescored {i + 1} of {len(cases)}; {_eta(i + 1, len(cases), start)}', flush=True)
    result = {'settings': ev, 'summary': summarize(per_subject), 'subjects': per_subject}
    (out / f'{subjects}_scores{suffix}.json').write_text(json.dumps(result, indent=1))
    return result


def predict_cases(runs: list[str | Path], local: str | Path, cases: list[str], folder: str | Path,
                  save_member_softmax: bool = False) -> dict:
    '''Predict cases that are not in the runs' own split (e.g. an external test
    set) with each run's ``best.keras``, and average the runs' softmax outputs.

    ``local`` holds the cases' arrays (``msd.to_local``). Each run predicts
    with its own ``evaluate`` settings (crop, margin, test-time
    augmentation). For each case, written to ``folder``:

    - ``<run name>/<case>.npz``: that run's ``labels`` (uint8), and with
      ``save_member_softmax`` its ``softmax`` (float16);
    - with more than one run, ``ensemble/<case>.npz``: the mean of the runs'
      softmax outputs (``softmax``, float16) and its argmax (``labels``).
      Averaging the softmax outputs of the five fold models is the usual way
      a cross-validation ensemble is formed (as in nnU-Net); the mean of
      softmax outputs is not a calibrated probability any more than each of
      them is.

    Arrays are on each case's brain box, as for :func:`evaluate_run`. A case
    whose files are all there is skipped, so an interrupted run resumes.
    Returns the per-case prediction times (s) and the folder.
    '''
    runs, folder = [Path(r) for r in runs], Path(folder)
    names = [r.name for r in runs]
    if len(set(names)) != len(names):
        raise ValueError(f'run folder names must differ: {names}')
    members = {r.name: (json.loads((r / 'config.json').read_text())) for r in runs}
    settings = {n: _evaluate_settings(cfg, {})[0] for n, cfg in members.items()}
    for n in names:
        (folder / n).mkdir(parents=True, exist_ok=True)
    ensemble = len(runs) > 1
    if ensemble:
        (folder / 'ensemble').mkdir(parents=True, exist_ok=True)
    (folder / 'settings.json').write_text(json.dumps(
        {'runs': [str(r) for r in runs], 'evaluate': settings,
         'save_member_softmax': save_member_softmax}, indent=1))

    def done(case):
        if any(_saved_labels(folder / n / f'{case}.npz', save_member_softmax) is None for n in names):
            return False
        return not ensemble or _saved_labels(folder / 'ensemble' / f'{case}.npz', True) is not None

    todo = [c for c in cases if not done(c)]
    print(f'{len(cases) - len(todo)} of {len(cases)} cases already predicted; {len(todo)} to do, '
          f'{len(runs)} model{"s" if len(runs) > 1 else ""} each')
    models = {}
    times = {}
    start = time.time()
    for i, s in enumerate(load_subjects(local, todo)):
        t0 = time.time()
        x = standardize(np.asarray(s.image), s.mean, s.std)
        total = None
        for run_dir in runs:
            n = run_dir.name
            ev = settings[n]
            if n not in models:
                models[n] = main_output(load_model(run_dir / 'best.keras'))
            p = predict_subject(models[n].predict_on_batch, x, crop=ev['crop'], margin=ev['margin'],
                                batch_size=ev['batch_size'], tta=ev['tta'],
                                divisor=2 ** (members[n]['model']['depth'] - 1))
            arrays = {'labels': p.argmax(-1).astype(np.uint8)}
            if save_member_softmax:
                arrays['softmax'] = p.astype(np.float16)
            np.savez_compressed(folder / n / f'{s.case}.npz', **arrays)
            total = p.astype(np.float64) if total is None else total + p
        if ensemble:
            mean = total / len(runs)
            np.savez_compressed(folder / 'ensemble' / f'{s.case}.npz',
                                labels=mean.argmax(-1).astype(np.uint8), softmax=mean.astype(np.float16))
        times[s.case] = time.time() - t0
        print(f'{i + 1} of {len(todo)}: {s.case} in {times[s.case]:.1f} s; {_eta(i + 1, len(todo), start)}',
              flush=True)
    return {'seconds': times, 'folder': str(folder)}


def score_cases(folder: str | Path, local: str | Path, cases: list[str], out: str | Path | None = None,
                empty: str = 'brats', image_voxels: int | dict = IMAGE_VOXELS) -> dict:
    '''Score saved predictions (``<folder>/<case>.npz``, key ``labels``)
    against the cases' reference labels in ``local`` (``msd.to_local``).

    The same scores as :func:`rescore_run` (per label, per region, and
    lesion-wise as an auxiliary metric), and the same file layout, with
    ``image_voxels`` either one number or one per case (the uncropped image
    size, for specificity). Saved to ``out`` if given; an existing file is
    read instead of scoring again. Raises if any case has no saved prediction.
    '''
    if out is not None and Path(out).exists():
        return json.loads(Path(out).read_text())
    folder = Path(folder)
    missing = [c for c in cases if not (folder / f'{c}.npz').exists()]
    if missing:
        raise FileNotFoundError(f'{len(missing)} of {len(cases)} cases have no saved prediction in '
                                f'{folder}, e.g. {missing[:3]}')
    per_subject = {}
    start = time.time()
    for i, s in enumerate(load_subjects(local, cases)):
        voxels = image_voxels[s.case] if isinstance(image_voxels, dict) else image_voxels
        pred = _saved_labels(folder / f'{s.case}.npz', False)
        per_subject[s.case] = _score_subject(pred, np.asarray(s.labels),
                                             {'empty': empty, 'image_voxels': voxels})
        if (i + 1) % 25 == 0 or i + 1 == len(cases):
            print(f'scored {i + 1} of {len(cases)}; {_eta(i + 1, len(cases), start)}', flush=True)
    result = {'settings': {'empty': empty, 'image_voxels': image_voxels},
              'summary': summarize(per_subject), 'subjects': per_subject}
    if out is not None:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(json.dumps(result, indent=1))
    return result


def _evaluate_settings(cfg: dict, overrides: dict) -> tuple[dict, str]:
    '''A run's evaluate settings with defaults and overrides, and the file name suffix.'''
    ev = {**DEFAULTS['evaluate'], **cfg['evaluate']}
    unknown = set(overrides) - set(ev)
    if unknown:
        raise KeyError(f'unknown evaluate settings {sorted(unknown)}')
    ev.update(overrides)
    suffix = ''.join(f'_{k}{v}' for k, v in sorted(overrides.items())
                     if not isinstance(v, list) and k not in SAVE_SETTINGS)
    return ev, suffix


def _saved_labels(path: Path, need_softmax: bool) -> np.ndarray | None:
    '''Saved labels of a subject, or None if missing (or without the softmax outputs needed).'''
    if not path.exists():
        return None
    with np.load(path) as f:
        if need_softmax and 'softmax' not in f:
            return None
        return f['labels']


def _score_subject(pred: np.ndarray, truth: np.ndarray, ev: dict) -> dict:
    return {'labels': label_scores(pred, truth, empty=ev['empty']),
            'regions': region_scores(pred, truth, empty=ev['empty'],
                                     image_voxels=ev['image_voxels']),
            'lesion_wise': lesion_wise_scores(pred, truth)}


def summarize(per_subject: dict) -> dict:
    '''Mean, median and count (non-NaN values) over subjects of each score.

    Lesion-wise scores (an auxiliary metric) are summarized under
    ``lesion_wise`` when present.
    '''
    rows = list(per_subject.values())
    out = {'labels': {}, 'regions': {}}
    keys = [k for k, v in rows[0]['labels'].items() if isinstance(v, float)]
    for k in keys:
        out['labels'][k] = _stats([r['labels'][k] for r in rows])
    for group, types in (('regions', float), ('lesion_wise', (int, float))):
        if group not in rows[0]:
            continue
        out[group] = {}
        for region, scores in rows[0][group].items():
            out[group][region] = {k: _stats([r[group][region][k] for r in rows])
                                  for k, v in scores.items()
                                  if isinstance(v, types) and not isinstance(v, bool)}
    return out


def _stats(values) -> dict:
    v = np.asarray(values, float)
    v = v[~np.isnan(v)]
    if not v.size:
        return {'mean': None, 'median': None, 'n': 0}
    return {'mean': float(v.mean()), 'median': float(np.median(v)), 'n': int(v.size)}


def run_seeds(config: dict, seeds: list[int]) -> dict:
    '''Run one config with several seeds; mean and standard deviation over seeds
    of each test-set mean score.'''
    outs = [run(config, seed=s) for s in seeds]
    per_seed = [json.loads((o / 'test_scores.json').read_text())['summary'] for o in outs]
    result = {}
    for group in ('labels', 'regions'):
        result[group] = {}
        for key, value in per_seed[0][group].items():
            if 'mean' in value:          # a label score
                v = np.array([s[group][key]['mean'] for s in per_seed], float)
                result[group][key] = _spread(v)
            else:                        # a region: its scores
                result[group][key] = {k: _spread(np.array([s[group][key][k]['mean']
                                                           for s in per_seed], float))
                                      for k in value}
    return result


def _spread(v: np.ndarray) -> dict:
    v = v[~np.isnan(v)]
    return {'mean': float(v.mean()) if v.size else None,
            'std': float(v.std(ddof=1)) if v.size > 1 else None, 'seeds': int(v.size)}


def _optimizer(tr: dict, steps: int):
    '''AdamW with a linear warm-up and cosine decay, as in DeepVoid's default.'''
    opt, sched = tr['optimizer'], tr['schedule']
    total = tr['epochs'] * steps
    warmup = sched['warmup_epochs'] * steps
    lr = keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=0.0, decay_steps=max(total - warmup, 1),
        alpha=sched['min_lr_ratio'], warmup_target=opt['learning_rate'], warmup_steps=warmup)
    return keras.optimizers.AdamW(learning_rate=lr, weight_decay=opt['weight_decay'],
                                  clipnorm=opt['clipnorm'])


def _check_same_config(cfg: dict, saved: Path) -> None:
    '''Refuse to resume with different settings, except the epoch count and evaluation.'''
    old = json.loads(saved.read_text())
    a, b = json.loads(json.dumps(cfg)), old
    for c in (a, b):
        c['training'].pop('epochs')
        c['training'].pop('resume')
        c.pop('evaluate')
    if a != b:
        raise ValueError(f'settings differ from the run being resumed in {saved.parent}; '
                         'use a new name for a new run')
