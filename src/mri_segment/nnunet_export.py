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

from . import msd, shards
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


def _export_case(cache: Path, images: Path, labels: Path | None, case: str) -> str:
    import nibabel as nib
    c = msd.load_case(cache / f'{case}.npz')
    x, y = uncrop(c)
    for k in range(x.shape[-1]):
        nib.save(nib.Nifti1Image(x[..., k], c['affine']), images / f'{case}_{k:04d}.nii.gz')
    # the label file last (or without labels, the last channel), so a case
    # interrupted halfway is redone
    if labels is not None:
        nib.save(nib.Nifti1Image(y, c['affine']), labels / f'{case}.nii.gz')
    return case


def export_dataset(cache: str | Path, raw_root: str | Path, cases: list[str], workers: int = 1) -> Path:
    '''Write the cached cases in nnU-Net's raw format under ``raw_root/DATASET_NAME``.

    Images go to ``imagesTr/<case>_000k.nii.gz``, one file per channel in the
    order of ``brats21.CHANNELS``, and labels to ``labelsTr/<case>.nii.gz``,
    with each case's original affine. Cases already written are skipped.
    With ``workers`` > 1 the cases are written by that many processes at
    once. Prints progress with an estimate of the time left.
    '''
    from concurrent.futures import ProcessPoolExecutor, as_completed
    out = Path(raw_root) / DATASET_NAME
    images, labels = out / 'imagesTr', out / 'labelsTr'
    images.mkdir(parents=True, exist_ok=True)
    labels.mkdir(parents=True, exist_ok=True)
    todo = [c for c in cases if not (labels / f'{c}.nii.gz').exists()]
    print(f'{len(cases) - len(todo)} of {len(cases)} cases already exported; {len(todo)} to do'
          + (f', {workers} at a time' if workers > 1 and todo else ''))
    start = time.time()

    def report(i):
        if i % 25 == 0 or i == len(todo):
            print(f'exported {i} of {len(todo)}; {_eta(i, len(todo), start)}', flush=True)

    if workers > 1 and len(todo) > 1:
        with ProcessPoolExecutor(workers) as pool:
            jobs = [pool.submit(_export_case, Path(cache), images, labels, c) for c in todo]
            for i, job in enumerate(as_completed(jobs), 1):
                job.result()
                report(i)
    else:
        for i, case in enumerate(todo, 1):
            _export_case(Path(cache), images, labels, case)
            report(i)
    (out / 'dataset.json').write_text(json.dumps(dataset_json(len(cases)), indent=1))
    return out


def export_images(cache: str | Path, images: str | Path, cases: list[str], workers: int = 1) -> Path:
    '''Write the cached cases' images, without labels, as nnU-Net's input for
    prediction: ``images/<case>_000k.nii.gz``, one file per channel in the
    order of ``brats21.CHANNELS`` (the order the model was trained with), on
    the original grid with each case's affine. Cases already written are
    skipped; ``workers`` as in :func:`export_dataset`.
    '''
    from concurrent.futures import ProcessPoolExecutor, as_completed
    images = Path(images)
    images.mkdir(parents=True, exist_ok=True)
    last = len(CHANNELS) - 1
    todo = [c for c in cases if not (images / f'{c}_{last:04d}.nii.gz').exists()]
    print(f'{len(cases) - len(todo)} of {len(cases)} cases already exported; {len(todo)} to do')
    start = time.time()
    if workers > 1 and len(todo) > 1:
        with ProcessPoolExecutor(workers) as pool:
            jobs = [pool.submit(_export_case, Path(cache), images, None, c) for c in todo]
            for i, job in enumerate(as_completed(jobs), 1):
                job.result()
                if i % 25 == 0 or i == len(todo):
                    print(f'exported {i} of {len(todo)}; {_eta(i, len(todo), start)}', flush=True)
    else:
        for i, case in enumerate(todo, 1):
            _export_case(Path(cache), images, None, case)
            if i % 25 == 0 or i == len(todo):
                print(f'exported {i} of {len(todo)}; {_eta(i, len(todo), start)}', flush=True)
    return images


def predict_command(images: str | Path, out: str | Path, trainer: str, plans: str, configuration: str,
                    fold: int, device: str = 'cuda') -> list[str]:
    '''``nnUNetv2_predict`` for the images written by :func:`export_images`
    with one trained fold. nnU-Net's defaults are kept (mirroring test-time
    augmentation, step size 0.5, ``checkpoint_final.pth``), as in the
    held-out predictions at the end of its training. ``--continue_prediction``
    skips cases already predicted, so an interrupted run resumes.
    '''
    return ['nnUNetv2_predict', '-i', str(images), '-o', str(out), '-d', str(DATASET_ID),
            '-c', configuration, '-tr', trainer, '-p', plans, '-f', str(int(fold)),
            '-device', device, '--continue_prediction']


def preprocessed_cases(folder: str | Path) -> list[str]:
    '''Case ids in an nnU-Net preprocessed data folder (one ``<case>.pkl`` per case).'''
    folder = Path(folder)
    return sorted(p.stem for p in folder.glob('*.pkl')) if folder.exists() else []


def folder_size(folder: str | Path) -> float:
    '''Total size of the files under ``folder``, in GB (10^9 bytes).'''
    return sum(p.stat().st_size for p in Path(folder).rglob('*') if p.is_file()) / 1e9


# The preprocessed data are also stored as a few large tar files, which a
# GPU session copies much faster than the loose files (see shards.py).
DATA_FOLDER = 'nnUNetPlans_3d_fullres'
SHARDS = 'shards'


def case_files(dataset: str | Path, case: str, data_folder: str = DATA_FOLDER, gt: bool = True) -> list[str]:
    '''Paths (relative to the dataset folder) of one case's preprocessed files:
    data, segmentation and properties, and the reference label file in
    ``gt_segmentations`` (read by nnU-Net's final validation) if ``gt``.'''
    names = [f'{data_folder}/{case}{s}' for s in ('.b2nd', '_seg.b2nd', '.pkl')]
    if gt:
        names.append(f'gt_segmentations/{case}.nii.gz')
    missing = [n for n in names if not (Path(dataset) / n).exists()]
    if missing:
        raise FileNotFoundError(f'{case}: missing {missing}')
    return names


def pack_shards(preprocessed_root: str | Path, cases: list[str], smoke_cases: list[str], staging: str | Path,
                cases_per_shard: int = 110, workers: int = 16, data_folder: str = DATA_FOLDER) -> dict:
    '''Store the preprocessed dataset as a few tar files in ``<dataset>/shards``.

    ``meta.tar`` holds the top-level files (plans, dataset.json, fingerprint,
    split file); ``smoke.tar`` the data of ``smoke_cases`` (no reference
    labels); ``part_00.tar``, ... the data and reference labels of all
    ``cases``, ``cases_per_shard`` each. Files are read ``workers`` at a time
    and staged in ``staging`` (a local folder). Tar files already there are
    kept, so an interrupted run continues. Writes and returns ``shards.json``
    (:func:`mri_segment.shards.pack`), which lists the cases in each file.
    '''
    dataset = Path(preprocessed_root) / DATASET_NAME
    parts = {f'part_{k:02d}.tar': cases[i:i + cases_per_shard]
             for k, i in enumerate(range(0, len(cases), cases_per_shard))}
    groups = {'meta.tar': [], 'smoke.tar': smoke_cases, **parts}
    plan = {'meta.tar': [p.name for p in sorted(dataset.iterdir()) if p.is_file()]}
    for name, cs in groups.items():
        if name != 'meta.tar':
            plan[name] = [f for c in cs for f in case_files(dataset, c, data_folder, gt=name != 'smoke.tar')]
    manifest = shards.pack(dataset, plan, dataset / SHARDS, staging, cases=groups, workers=workers)
    manifest['data_folder'] = data_folder
    (dataset / SHARDS / 'shards.json').write_text(json.dumps(manifest, indent=1))
    return manifest


def unpack_shards(preprocessed_root: str | Path, dest_root: str | Path, names: list[str], workers: int = 4) -> float:
    '''Copy the tar files ``names`` from ``<preprocessed_root>/<dataset>/shards``
    and unpack them into ``<dest_root>/<dataset>`` (:func:`mri_segment.shards.unpack`).
    Returns the copy speed in GB/s.'''
    return shards.unpack(Path(preprocessed_root) / DATASET_NAME / SHARDS, names,
                         Path(dest_root) / DATASET_NAME, workers)


def trainer_script(trainer: str, plans: str, configuration: str, fold: int, device: str, train: bool) -> str:
    '''Python code that builds an nnU-Net trainer through nnU-Net's own
    ``get_trainer_from_args`` and then trains it (``train``) or only
    initializes it (network, loss, optimizer), as a check that costs no GPU time.'''
    return ('import torch\n'
            'from nnunetv2.run.run_training import get_trainer_from_args\n'
            f't = get_trainer_from_args({str(DATASET_ID)!r}, {configuration!r}, {int(fold)}, {trainer!r}, '
            f'{plans!r}, device=torch.device({device!r}))\n'
            + ('t.run_training()\n' if train else "t.initialize()\nprint('built and initialized', type(t).__name__)\n"))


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
        found = set(preprocessed_cases(data))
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
