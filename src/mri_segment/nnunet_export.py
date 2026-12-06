'''Running nnU-Net v2 on the same BraTS 2021 cases and folds as our own U-Net.

nnU-Net (Isensee et al. 2021, Nature Methods; arXiv:1809.10486) is used here
as an established reference model, trained by its own code with its own
settings. This module only moves data in and out of it:

- :func:`export_dataset` writes the cached cases (``msd.cache_all``) back on
  their original grid in nnU-Net's raw dataset format. The labels are
  already in nnU-Net's numbering for BraTS: its own BraTS 2021 conversion
  (``nnunetv2.dataset_conversion.Dataset137_BraTS21``) maps 2 -> 1, 1 -> 2
  and 4 -> 3, as :mod:`mri_segment.brats21` does, and ``dataset.json``
  declares the same three regions (whole tumor, tumor core, enhancing tumor),
  so nnU-Net trains on the regions, as in that conversion.
- :func:`write_splits` writes our folds (``brats21.save_folds``) as nnU-Net's
  ``splits_final.json``. nnU-Net uses an existing split file instead of
  making its own (``nnUNetTrainer.do_split``). Its own default would be the
  same procedure (sorted case ids, ``KFold(5, shuffle=True,
  random_state=12345)``), but the file makes the folds explicit.
- :func:`score_fold` scores nnU-Net's predictions for the held-out cases of a
  fold with :mod:`mri_segment.metrics`, the same code that scores our models.
'''

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from . import msd
from .brats21 import CHANNELS
from .metrics import region_scores
from .msd import _eta

DATASET_ID = 137
DATASET_NAME = f'Dataset{DATASET_ID:03d}_BraTS2021'
REGION_LABELS = {'background': 0, 'whole tumor': [1, 2, 3], 'tumor core': [2, 3], 'enhancing tumor': [3]}


def uncrop(case: dict) -> tuple[np.ndarray, np.ndarray]:
    '''Image and labels of a cached case put back on the original grid (zeros outside the box).'''
    shape = tuple(int(s) for s in case['shape'])
    box = tuple(slice(int(a), int(b)) for a, b in case['box'])
    image = np.zeros((*shape, case['image'].shape[-1]), case['image'].dtype)
    labels = np.zeros(shape, np.uint8)
    image[box] = case['image']
    labels[box] = case['labels']
    return image, labels


def dataset_json(n_cases: int) -> dict:
    '''nnU-Net's ``dataset.json`` for these data, with region-based labels as in Dataset137_BraTS21.'''
    return {'channel_names': {str(k): name for k, name in enumerate(CHANNELS)},
            'labels': REGION_LABELS,
            'regions_class_order': [1, 2, 3],
            'numTraining': n_cases,
            'file_ending': '.nii.gz',
            'name': 'BraTS2021',
            'reference': 'Baid et al. 2021, arXiv:2107.02314',
            'license': 'see the BraTS challenge terms on Synapse (syn51156910)',
            'release': 'BraTS 2023 adult glioma training data, cached by notebook 04'}


def export_dataset(cache: str | Path, raw_root: str | Path, cases: list[str]) -> Path:
    '''Write the cached cases in nnU-Net's raw format under ``raw_root/DATASET_NAME``.

    Images go to ``imagesTr/<case>_000k.nii.gz``, one file per channel in the
    order of ``brats21.CHANNELS``, and labels to ``labelsTr/<case>.nii.gz``,
    with each case's original affine. Cases already written are skipped.
    Prints progress with an estimate of the time left.
    '''
    import nibabel as nib
    out = Path(raw_root) / DATASET_NAME
    images, labels = out / 'imagesTr', out / 'labelsTr'
    images.mkdir(parents=True, exist_ok=True)
    labels.mkdir(parents=True, exist_ok=True)
    todo = [c for c in cases if not (labels / f'{c}.nii.gz').exists()]
    print(f'{len(cases) - len(todo)} of {len(cases)} cases already exported; {len(todo)} to do')
    start = time.time()
    for i, case in enumerate(todo):
        c = msd.load_case(Path(cache) / f'{case}.npz')
        x, y = uncrop(c)
        for k in range(x.shape[-1]):
            nib.save(nib.Nifti1Image(x[..., k], c['affine']), images / f'{case}_{k:04d}.nii.gz')
        # the label file last, so a case interrupted halfway is redone
        nib.save(nib.Nifti1Image(y, c['affine']), labels / f'{case}.nii.gz')
        if (i + 1) % 25 == 0 or i + 1 == len(todo):
            print(f'exported {i + 1} of {len(todo)}; {_eta(i + 1, len(todo), start)}', flush=True)
    (out / 'dataset.json').write_text(json.dumps(dataset_json(len(cases)), indent=1))
    return out


def write_splits(folds_path: str | Path, preprocessed_root: str | Path) -> Path:
    '''Copy the folds saved by ``brats21.save_folds`` to nnU-Net's ``splits_final.json``.

    The case ids must be the ones nnU-Net found when preprocessing (the files
    in its ``nnUNetPlans_3d_fullres`` folder); a mismatch is an error. An
    existing split file that differs is an error too, since runs may use it.
    '''
    folds = json.loads(Path(folds_path).read_text())['folds']
    splits = [{'train': f['train'], 'val': f['val']} for f in folds]
    folder = Path(preprocessed_root) / DATASET_NAME
    data = folder / 'nnUNetPlans_3d_fullres'
    if data.exists():
        found = {p.name.split('.')[0] for p in data.iterdir()
                 if p.suffix in ('.npz', '.b2nd') and not p.name.endswith('_seg.b2nd')}
        ours = set(splits[0]['train']) | set(splits[0]['val'])
        if found != ours:
            raise ValueError(f'{len(found ^ ours)} case ids differ between the folds and {data}, '
                             f'e.g. {sorted(found ^ ours)[:3]}')
    else:
        print(f'CHECK: {data} not found, so the case ids were not compared with nnU-Net\'s')
    path = folder / 'splits_final.json'
    if path.exists():
        if json.loads(path.read_text()) != splits:
            raise ValueError(f'{path} holds other splits; runs may use them, so it is not replaced')
        print(f'{path} already holds these folds')
        return path
    folder.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(splits, indent=1))
    return path


def epoch_times(log_folder: str | Path) -> list[float]:
    '''Seconds per epoch from the ``training_log_*.txt`` files nnU-Net writes in a fold folder.'''
    times = []
    for log in sorted(Path(log_folder).glob('training_log_*.txt')):
        for line in log.read_text().splitlines():
            if 'Epoch time:' in line:
                times.append(float(line.split('Epoch time:')[1].split('s')[0]))
    return times


def score_fold(pred_folder: str | Path, cache: str | Path, cases: list[str],
               out: str | Path | None = None) -> dict:
    '''Region scores (WT, TC, ET; Dice, HD95 and the rest of ``metrics.region_scores``)
    of nnU-Net's predicted label files for ``cases``.

    The predictions are on the original grid; they are cropped to each case's
    brain box, the same voxels our models are scored on. Every predicted voxel
    outside the box is counted and reported (it should be 0, since the image
    is 0 there). Saved to ``out`` (JSON) if given; an existing file is read
    instead of scoring again.
    '''
    import nibabel as nib
    if out is not None and Path(out).exists():
        return json.loads(Path(out).read_text())
    scores, outside = {}, {}
    start = time.time()
    for i, case in enumerate(cases):
        c = msd.load_case(Path(cache) / f'{case}.npz')
        pred = np.asarray(nib.load(Path(pred_folder) / f'{case}.nii.gz').dataobj).astype(np.uint8)
        if pred.shape != tuple(c['shape']):
            raise ValueError(f'{case}: prediction {pred.shape}, image {tuple(c["shape"])}')
        box = tuple(slice(int(a), int(b)) for a, b in c['box'])
        outside[case] = int((pred > 0).sum() - (pred[box] > 0).sum())
        scores[case] = region_scores(pred[box], c['labels'])
        if (i + 1) % 50 == 0 or i + 1 == len(cases):
            print(f'scored {i + 1} of {len(cases)}; {_eta(i + 1, len(cases), start)}', flush=True)
    result = {'per_case': scores, 'predicted_outside_box': outside}
    if out is not None:
        Path(out).write_text(json.dumps(result, indent=1))
    return result
