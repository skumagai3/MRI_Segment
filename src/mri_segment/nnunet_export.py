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


def _export_case(cache: Path, images: Path, labels: Path, case: str) -> str:
    import nibabel as nib
    c = msd.load_case(cache / f'{case}.npz')
    x, y = uncrop(c)
    for k in range(x.shape[-1]):
        nib.save(nib.Nifti1Image(x[..., k], c['affine']), images / f'{case}_{k:04d}.nii.gz')
    # the label file last, so a case interrupted halfway is redone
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


def preprocessed_cases(folder: str | Path) -> list[str]:
    '''Case ids in an nnU-Net preprocessed data folder (one ``<case>.pkl`` per case).'''
    folder = Path(folder)
    return sorted(p.stem for p in folder.glob('*.pkl')) if folder.exists() else []


def folder_size(folder: str | Path) -> float:
    '''Total size of the files under ``folder``, in GB (10^9 bytes).'''
    return sum(p.stat().st_size for p in Path(folder).rglob('*') if p.is_file()) / 1e9


# Packing the preprocessed data. Drive is slow at reading many files one
# after another (about 4 s per file was seen when copying nnU-Net's
# preprocessed files to a Colab runtime), so the files are stored a second
# time as a few large tar files, which a training session copies and unpacks
# on the Colab disk. The tar files are not compressed: nnU-Net's files are.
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


def _copy_all(pairs: list[tuple[Path, Path]], workers: int) -> None:
    import shutil
    from concurrent.futures import ThreadPoolExecutor
    for dst in {d.parent for _, d in pairs}:
        dst.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(lambda sd: shutil.copyfile(*sd), pairs))


def _write_tar(dataset: Path, names: list[str], out: Path, staging: Path, workers: int) -> int:
    '''Copy ``names`` from ``dataset`` to ``staging`` (``workers`` at a time), tar them
    there and copy the tar to ``out``. Returns the tar's size in bytes.'''
    import shutil
    import tarfile
    shutil.rmtree(staging, ignore_errors=True)
    _copy_all([(dataset / n, staging / 'files' / n) for n in names], workers)
    local = staging / out.name
    with tarfile.open(local, 'w') as tar:
        for n in names:
            tar.add(staging / 'files' / n, arcname=n)
    size = local.stat().st_size
    shutil.copyfile(local, out.with_suffix('.part'))
    out.with_suffix('.part').rename(out)      # a tar on Drive is always complete
    shutil.rmtree(staging, ignore_errors=True)
    return size


def pack_shards(preprocessed_root: str | Path, cases: list[str], smoke_cases: list[str], staging: str | Path,
                cases_per_shard: int = 110, workers: int = 16, data_folder: str = DATA_FOLDER) -> dict:
    '''Store the preprocessed dataset as a few tar files in ``<dataset>/shards``.

    ``meta.tar`` holds the top-level files (plans, dataset.json, fingerprint,
    split file); ``smoke.tar`` the data of ``smoke_cases`` (no reference
    labels); ``part_00.tar``, ... the data and reference labels of all
    ``cases``, ``cases_per_shard`` each. Files are read ``workers`` at a time
    and staged in ``staging`` (a local folder). Tar files already there are
    kept, so an interrupted run continues. Writes and returns ``shards.json``,
    which lists the cases in each file. Prints progress with the time left.
    '''
    dataset = Path(preprocessed_root) / DATASET_NAME
    out = dataset / SHARDS
    out.mkdir(exist_ok=True)
    parts = {f'part_{k:02d}.tar': cases[i:i + cases_per_shard]
             for k, i in enumerate(range(0, len(cases), cases_per_shard))}
    plan = {'meta.tar': ([p.name for p in sorted(dataset.iterdir()) if p.is_file()], []),
            'smoke.tar': (None, smoke_cases)}
    plan.update({name: (None, c) for name, c in parts.items()})
    todo = [name for name in plan if not (out / name).exists()]
    print(f'{len(plan) - len(todo)} of {len(plan)} tar files already on Drive; {len(todo)} to write')
    start, done_cases = time.time(), 0
    total_cases = sum(len(plan[n][1]) for n in todo)
    for name in todo:
        files, cs = plan[name]
        if files is None:
            files = [f for c in cs for f in case_files(dataset, c, data_folder, gt=name != 'smoke.tar')]
        size = _write_tar(dataset, files, out / name, Path(staging), workers)
        done_cases += len(cs)
        print(f'{name}: {len(files)} files, {size / 1e9:.2f} GB; '
              + (_eta(done_cases, total_cases, start) if cs else f'{(time.time() - start) / 60:.1f} min elapsed'),
              flush=True)
    manifest = {'data_folder': data_folder,
                'files': {name: {'cases': plan[name][1], 'bytes': (out / name).stat().st_size} for name in plan}}
    (out / 'shards.json').write_text(json.dumps(manifest, indent=1))
    return manifest


def unpack_shards(preprocessed_root: str | Path, dest_root: str | Path, names: list[str], workers: int = 4) -> float:
    '''Copy the tar files ``names`` from ``<preprocessed_root>/<dataset>/shards``
    (``workers`` at a time), unpack them into ``<dest_root>/<dataset>`` and delete
    the copies. Prints the time taken and the copy speed; returns the speed in GB/s.'''
    import shutil
    import tarfile
    src = Path(preprocessed_root) / DATASET_NAME / SHARDS
    dst = Path(dest_root) / DATASET_NAME
    tmp = Path(dest_root) / '_tars'
    start = time.time()
    _copy_all([(src / n, tmp / n) for n in names], workers)
    copy_s = time.time() - start
    size = sum((tmp / n).stat().st_size for n in names)
    for n in names:
        with tarfile.open(tmp / n) as tar:
            tar.extractall(dst, filter='data')
        (tmp / n).unlink()
    shutil.rmtree(tmp, ignore_errors=True)
    rate = size / 1e9 / max(copy_s, 1e-3)
    print(f'copied {len(names)} tar files ({size / 1e9:.2f} GB) in {copy_s / 60:.1f} min ({rate * 1000:.0f} MB/s), '
          f'unpacked in {(time.time() - start - copy_s) / 60:.1f} min')
    return rate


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
