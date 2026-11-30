'''The Medical Segmentation Decathlon brain tumour task (Task01_BrainTumour).

484 labelled multimodal MRI cases, each a 4D NIfTI image of shape
(240, 240, 155, 4) at 1 mm isotropic spacing with the channels FLAIR, T1w,
T1gd and T2w, and a label image of shape (240, 240, 155):

    0 background, 1 edema, 2 non-enhancing tumour, 3 enhancing tumour

(from the dataset's ``dataset.json``). The data are licensed CC-BY-SA 4.0.
The Decathlon is described by Simpson et al. 2019 (arXiv:1902.09063) and
Antonelli et al. 2022 (Nature Communications).

This module downloads the archive, crops each case to the bounding box of
its brain voxels and caches it as one compressed ``.npz`` per subject.
Intensities are kept as they are (no normalization), so any normalization
can be chosen later.
'''

from __future__ import annotations

import json
import tarfile
import time
import urllib.request
from pathlib import Path

import numpy as np

URL = 'https://msd-for-monai.s3-us-west-2.amazonaws.com/Task01_BrainTumour.tar'
CHANNELS = ('FLAIR', 'T1w', 'T1gd', 'T2w')
LABELS = ('background', 'edema', 'non-enhancing tumour', 'enhancing tumour')

# The regions BraTS is scored on, as sets of MSD labels: whole tumour (all
# tumour labels), tumour core (everything but edema) and enhancing tumour.
REGIONS = {'WT': (1, 2, 3), 'TC': (2, 3), 'ET': (3,)}
REGION_NAMES = {'WT': 'whole tumour', 'TC': 'tumour core', 'ET': 'enhancing tumour'}


def _eta(done: int, total: int, start: float) -> str:
    elapsed = time.time() - start
    if done == 0:
        return 'ETA unknown'
    left = elapsed / done * (total - done)
    return f'{elapsed / 60:.1f} min elapsed, about {left / 60:.1f} min left'


def download(path: str | Path, url: str = URL, chunk: int = 1 << 23) -> Path:
    '''Download the archive to ``path``, resuming a partial download.

    Prints progress with an estimate of the time left about every 5%.
    '''
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(urllib.request.Request(url, method='HEAD'), timeout=60) as r:
        total = int(r.headers['Content-Length'])
    have = path.stat().st_size if path.exists() else 0
    if have == total:
        print(f'{path.name} already downloaded ({total / 1e9:.2f} GB)')
        return path
    request = urllib.request.Request(url, headers={'Range': f'bytes={have}-'} if have else {})
    start, got, next_report = time.time(), 0, 0.0
    with urllib.request.urlopen(request, timeout=60) as r, open(path, 'ab' if have else 'wb') as f:
        while True:
            block = r.read(chunk)
            if not block:
                break
            f.write(block)
            got += len(block)
            frac = (have + got) / total
            if frac >= next_report:
                print(f'downloaded {(have + got) / 1e9:.2f} of {total / 1e9:.2f} GB '
                      f'({100 * frac:.0f}%); {_eta(got, total - have, start)}', flush=True)
                next_report += 0.05
    if path.stat().st_size != total:
        raise OSError(f'{path} has {path.stat().st_size} bytes, expected {total}; run again to resume')
    return path


def extract(archive: str | Path, folder: str | Path) -> Path:
    '''Unpack the archive into ``folder``; returns the Task01_BrainTumour folder.

    macOS resource files (names starting with ``._``) in the archive are skipped.
    '''
    folder = Path(folder)
    task = folder / 'Task01_BrainTumour'
    if (task / 'dataset.json').exists() and len(list((task / 'labelsTr').glob('BRATS_*.nii.gz'))) == 484:
        print(f'already extracted in {task}')
        return task
    start = time.time()
    with tarfile.open(archive) as t:
        members = [m for m in t.getmembers() if not Path(m.name).name.startswith('._')]
        kwargs = {'filter': 'data'} if hasattr(tarfile, 'data_filter') else {}
        t.extractall(folder, members=members, **kwargs)
    print(f'extracted {len(members)} files in {(time.time() - start) / 60:.1f} min')
    return task


def case_ids(task: str | Path) -> list[str]:
    '''Subject ids of the labelled cases, as listed in ``dataset.json``.'''
    info = json.loads((Path(task) / 'dataset.json').read_text())
    return sorted(Path(entry['label']).name.replace('.nii.gz', '') for entry in info['training'])


def read_case(task: str | Path, case: str):
    '''Image (x, y, z, 4) as float32, labels (x, y, z) as uint8, and the 4x4 affine.'''
    import nibabel as nib
    image = nib.load(Path(task) / 'imagesTr' / f'{case}.nii.gz')
    label = nib.load(Path(task) / 'labelsTr' / f'{case}.nii.gz')
    x = np.asarray(image.dataobj, dtype=np.float32)
    y = np.asarray(label.dataobj).astype(np.uint8)
    if x.shape[:3] != y.shape or x.shape[3] != len(CHANNELS):
        raise ValueError(f'{case}: image {x.shape} and labels {y.shape} do not match')
    return x, y, image.affine


def brain_box(x: np.ndarray) -> tuple[slice, slice, slice]:
    '''Bounding box of the voxels that are non-zero in any channel.

    The images are skull-stripped, so voxels outside the brain are exactly 0.
    '''
    idx = np.argwhere((x != 0).any(-1))
    lo, hi = idx.min(0), idx.max(0) + 1
    return tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))


def preprocess(task: str | Path, case: str) -> dict:
    '''One case cropped to its brain bounding box, with what is needed to undo the crop.

    Intensities are whole numbers in this dataset, so they are stored as int16
    when they fit (checked here), which loses nothing.
    '''
    x, y, affine = read_case(task, case)
    box = brain_box(x)
    if (y > 0).sum() != (y[box] > 0).sum():
        raise ValueError(f'{case}: tumour labels outside the brain bounding box')
    xc, yc = x[box], y[box]
    whole = np.array_equal(xc, np.round(xc))
    fits = xc.min() >= np.iinfo(np.int16).min and xc.max() <= np.iinfo(np.int16).max
    xc = xc.astype(np.int16) if whole and fits else xc
    brain = (xc != 0).any(-1)
    counted = brain | (yc > 0)        # brain voxels, plus any labelled voxel outside them
    return {
        'image': xc, 'labels': yc, 'affine': affine,
        'shape': np.array(x.shape[:3]), 'box': np.array([[s.start, s.stop] for s in box]),
        'label_counts': np.bincount(yc[counted], minlength=len(LABELS)),
        'labelled_outside_brain': int(((yc > 0) & ~brain).sum()),
        'brain_voxels': int(brain.sum()),
    }


def save_case(case: dict, path: str | Path) -> None:
    path = Path(path)
    tmp = path.with_name(path.name + '.tmp.npz')
    np.savez_compressed(tmp, **case)
    tmp.replace(path)


def load_case(path: str | Path) -> dict:
    with np.load(path) as f:
        return {k: f[k] for k in f.files}


def cache_all(task: str | Path, folder: str | Path, cases: list[str] | None = None) -> list[str]:
    '''Preprocess every case into ``folder/<case>.npz``, skipping those already there.

    Writes ``folder/subjects.json`` with each case's shape, crop box, label
    counts and number of brain voxels. Prints progress with an estimate of
    the time left.
    '''
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    cases = case_ids(task) if cases is None else cases
    todo = [c for c in cases if not (folder / f'{c}.npz').exists()]
    print(f'{len(cases) - len(todo)} of {len(cases)} cases already cached; {len(todo)} to do')
    start = time.time()
    for i, case in enumerate(todo):
        save_case(preprocess(task, case), folder / f'{case}.npz')
        if (i + 1) % 10 == 0 or i + 1 == len(todo):
            print(f'cached {i + 1} of {len(todo)}; {_eta(i + 1, len(todo), start)}', flush=True)
    summary = {}
    for case in cases:
        with np.load(folder / f'{case}.npz') as f:
            summary[case] = {'shape': f['shape'].tolist(), 'box': f['box'].tolist(),
                             'cropped_shape': list(f['labels'].shape),
                             'label_counts': f['label_counts'].tolist(),
                             'brain_voxels': int(f['brain_voxels']),
                             'labelled_outside_brain': int(f['labelled_outside_brain'])}
    (folder / 'subjects.json').write_text(json.dumps(summary, indent=1))
    return cases


def subject_split(cases: list[str], fractions=(0.7, 0.15, 0.15), seed: int = 12) -> dict:
    '''Random split of subjects into train, val and test, fixed by ``seed``.

    Every subject is in exactly one part, so no voxel of a validation or test
    subject is ever seen in training.
    '''
    if not np.isclose(sum(fractions), 1.0):
        raise ValueError('fractions must sum to 1')
    order = np.random.default_rng(seed).permutation(sorted(cases))
    n_val = int(round(fractions[1] * len(order)))
    n_test = int(round(fractions[2] * len(order)))
    n_train = len(order) - n_val - n_test
    parts = {'train': order[:n_train], 'val': order[n_train:n_train + n_val],
             'test': order[n_train + n_val:]}
    return {k: sorted(v.tolist()) for k, v in parts.items()}


def region_masks(labels: np.ndarray) -> dict[str, np.ndarray]:
    '''Boolean masks of the BraTS regions (WT, TC, ET) for a label array.'''
    return {name: np.isin(labels, ids) for name, ids in REGIONS.items()}
