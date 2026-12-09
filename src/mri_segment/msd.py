'''The Medical Segmentation Decathlon brain tumor task (Task01_BrainTumour).

484 labelled multimodal MRI cases, each a 4D NIfTI image of shape
(240, 240, 155, 4) at 1 mm isotropic spacing with the channels FLAIR, T1w,
T1gd and T2w, and a label image of shape (240, 240, 155):

    0 background, 1 edema, 2 non-enhancing tumor, 3 enhancing tumor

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
import os
import tarfile
import time
import urllib.request
from contextlib import contextmanager
from pathlib import Path

import numpy as np

URL = 'https://msd-for-monai.s3-us-west-2.amazonaws.com/Task01_BrainTumour.tar'
CHANNELS = ('FLAIR', 'T1w', 'T1gd', 'T2w')
LABELS = ('background', 'edema', 'non-enhancing tumor', 'enhancing tumor')

# The regions BraTS is scored on, as sets of MSD labels: whole tumor (all
# tumor labels), tumor core (everything but edema) and enhancing tumor.
REGIONS = {'WT': (1, 2, 3), 'TC': (2, 3), 'ET': (3,)}
REGION_NAMES = {'WT': 'whole tumor', 'TC': 'tumor core', 'ET': 'enhancing tumor'}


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


def preprocess(task: str | Path, case: str, read=read_case, labels_outside_box: str = 'error') -> dict:
    '''One case cropped to its brain bounding box, with what is needed to undo the crop.

    Intensities are whole numbers in this dataset, so they are stored as int16
    when they fit (checked here), which loses nothing. ``read(task, case)``
    reads a case as in :func:`read_case`; another dataset passes its own
    reader (e.g. :func:`mri_segment.brats21.read_case`).

    Tumor labels outside the brain bounding box would be lost by the crop.
    With ``labels_outside_box='error'`` (the default) such a case raises a
    ValueError; with ``'extend'`` the box is widened to hold every labelled
    voxel too, so nothing is cropped (image voxels there are 0). Either way
    ``labelled_outside_brain`` counts the labelled voxels where every channel
    is 0.
    '''
    if labels_outside_box not in ('error', 'extend'):
        raise ValueError(f"labels_outside_box must be 'error' or 'extend', not {labels_outside_box!r}")
    x, y, affine = read(task, case)
    box = brain_box(x)
    if (y > 0).sum() != (y[box] > 0).sum():
        if labels_outside_box == 'error':
            raise ValueError(f'{case}: tumor labels outside the brain bounding box')
        idx = np.argwhere(y > 0)
        box = tuple(slice(min(s.start, int(a)), max(s.stop, int(b) + 1))
                    for s, a, b in zip(box, idx.min(0), idx.max(0)))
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


@contextmanager
def open_npz(path: str | Path):
    '''``np.load`` of a cached ``.npz``, dropped from the file cache when done.

    Reading every case once through the Google Drive mount took Colab's
    system RAM to about 26 GB, mostly Linux's file cache (13 GB of it still
    held after the run) and the Drive process, while Python itself used about
    0.3 GB. Each case is read once per pass, so keeping it cached gains
    nothing. ``posix_fadvise`` does not exist on
    macOS or Windows; there the file is just read.
    '''
    with open(path, 'rb') as fh:
        with np.load(fh) as f:
            yield f
        if hasattr(os, 'posix_fadvise'):
            os.posix_fadvise(fh.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)


def load_case(path: str | Path) -> dict:
    with open_npz(path) as f:
        return {k: f[k] for k in f.files}


def cache_all(task: str | Path, folder: str | Path, cases: list[str] | None = None,
              read=read_case) -> list[str]:
    '''Preprocess every case into ``folder/<case>.npz``, skipping those already there.

    Writes ``folder/subjects.json`` with each case's shape, crop box, label
    counts and number of brain voxels. Prints progress with an estimate of
    the time left. ``read`` is passed on to :func:`preprocess`; with another
    reader, give ``cases`` too, since :func:`case_ids` lists this dataset's.
    '''
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    cases = case_ids(task) if cases is None else cases
    todo = [c for c in cases if not (folder / f'{c}.npz').exists()]
    print(f'{len(cases) - len(todo)} of {len(cases)} cases already cached; {len(todo)} to do')
    start = time.time()
    for i, case in enumerate(todo):
        save_case(preprocess(task, case, read), folder / f'{case}.npz')
        if (i + 1) % 10 == 0 or i + 1 == len(todo):
            print(f'cached {i + 1} of {len(todo)}; {_eta(i + 1, len(todo), start)}', flush=True)
    summary = {}
    for case in cases:
        with open_npz(folder / f'{case}.npz') as f:
            summary[case] = {'shape': f['shape'].tolist(), 'box': f['box'].tolist(),
                             'cropped_shape': list(f['labels'].shape),
                             'label_counts': f['label_counts'].tolist(),
                             'brain_voxels': int(f['brain_voxels']),
                             'labelled_outside_brain': int(f['labelled_outside_brain'])}
    (folder / 'subjects.json').write_text(json.dumps(summary, indent=1))
    return cases


def mask_signature(image: np.ndarray) -> dict:
    '''What :func:`case_groups` compares between cases.

    ``brain_voxels`` is the number of voxels that are non-zero in any
    channel, ``by_channels`` how many of those are non-zero in exactly 1, 2,
    3 or 4 channels, and ``mask_hash`` a hash of the brain mask itself.
    Rescaling a channel's intensities changes none of them.
    '''
    import hashlib
    nonzero = (image != 0)
    brain = nonzero.any(-1)
    counts = np.bincount(nonzero.sum(-1)[brain], minlength=image.shape[-1] + 1)[1:]
    return {'brain_voxels': int(brain.sum()), 'by_channels': counts.tolist(),
            'mask_hash': hashlib.sha1(np.packbits(brain).tobytes()
                                      + str(brain.shape).encode()).hexdigest()}


def case_groups(cache: str | Path, cases: list[str]) -> list[list[str]]:
    '''Groups of cases that share a brain mask, to keep together in the split.

    Some cases in this dataset are the same scans with each channel's
    intensities rescaled, mostly with different labels, and others share an
    identical brain mask but have different images. Two cases are put in
    the same group if their brain masks are identical (same hash) or they have
    the same ``brain_voxels`` and ``by_channels`` (see :func:`mask_signature`).
    Groups are joined transitively. Only groups of two or more cases are
    returned. This finds cases that share a mask exactly; copies that were
    processed differently would not be found.

    The signatures are saved to ``cache/signatures.json`` and reused.
    '''
    cache = Path(cache)
    path = cache / 'signatures.json'
    sigs = json.loads(path.read_text()) if path.exists() else {}
    todo = [c for c in cases if c not in sigs]
    start = time.time()
    for i, case in enumerate(todo):
        with open_npz(cache / f'{case}.npz') as f:
            sigs[case] = mask_signature(f['image'])
        if (i + 1) % 50 == 0 or i + 1 == len(todo):
            path.write_text(json.dumps(sigs, indent=1))
            print(f'checked {i + 1} of {len(todo)} cases; {_eta(i + 1, len(todo), start)}', flush=True)
    parent = {c: c for c in cases}

    def root(c):
        while parent[c] != c:
            parent[c] = parent[parent[c]]
            c = parent[c]
        return c

    for key in (lambda s: s['mask_hash'], lambda s: (s['brain_voxels'], tuple(s['by_channels']))):
        first = {}
        for c in sorted(cases):
            k = key(sigs[c])
            if k in first:
                parent[root(c)] = root(first[k])
            else:
                first[k] = c
    groups = {}
    for c in sorted(cases):
        groups.setdefault(root(c), []).append(c)
    return sorted(g for g in groups.values() if len(g) > 1)


def pair_report(cache: str | Path, a: str, b: str) -> dict:
    '''How alike two cached cases are, to check a group from :func:`case_groups`.

    ``channel_corr`` is the Pearson correlation of each channel between the
    two cases over the voxels that are non-zero in that channel in either
    case (None if the crops differ in shape). It is 1 for a copy whose
    intensities were rescaled. ``tumor_dice`` is the Dice coefficient of the
    two tumor masks (any label > 0), and ``label_agreement`` the fraction of
    voxels labelled tumor in either case that have the same label in both.
    '''
    ca, cb = load_case(Path(cache) / f'{a}.npz'), load_case(Path(cache) / f'{b}.npz')
    report = {'same_shape': ca['labels'].shape == cb['labels'].shape}
    if not report['same_shape']:
        return dict(report, channel_corr=None, tumor_dice=None, label_agreement=None)
    xa, xb = ca['image'].astype(np.float64), cb['image'].astype(np.float64)
    corr = []
    for k in range(xa.shape[-1]):
        m = (xa[..., k] != 0) | (xb[..., k] != 0)
        va, vb = xa[..., k][m], xb[..., k][m]
        corr.append(float(np.corrcoef(va, vb)[0, 1]) if m.sum() > 1 and va.std() > 0 and vb.std() > 0
                    else None)
    ta, tb = ca['labels'] > 0, cb['labels'] > 0
    either = ta | tb
    dice = 2 * (ta & tb).sum() / (ta.sum() + tb.sum()) if either.any() else 1.0
    agree = (ca['labels'][either] == cb['labels'][either]).mean() if either.any() else 1.0
    return dict(report, channel_corr=corr, tumor_dice=float(dice), label_agreement=float(agree))


def subject_split(cases: list[str], fractions=(0.7, 0.15, 0.15), seed: int = 12,
                  groups: list[list[str]] | None = None) -> dict:
    '''Random split of subjects into train, val and test, fixed by ``seed``.

    Every subject is in exactly one part, so no voxel of a validation or test
    subject is ever seen in training. With ``groups`` (from
    :func:`case_groups`), the cases of a group always go to the same part, so a
    copy of a test subject cannot be in training. The groups are dealt out
    in random order, each to the part furthest below its target size, so the
    part sizes can miss the fractions by a few subjects. Without ``groups``
    the split is the same as before groups were added.
    '''
    if not np.isclose(sum(fractions), 1.0):
        raise ValueError('fractions must sum to 1')
    n = len(cases)
    n_val = int(round(fractions[1] * n))
    n_test = int(round(fractions[2] * n))
    n_train = n - n_val - n_test
    if groups is None:
        order = np.random.default_rng(seed).permutation(sorted(cases))
        parts = {'train': order[:n_train], 'val': order[n_train:n_train + n_val],
                 'test': order[n_train + n_val:]}
        return {k: sorted(v.tolist()) for k, v in parts.items()}
    grouped = {c for g in groups for c in g}
    if not grouped <= set(cases):
        raise ValueError('groups contain cases that are not in cases')
    units = [sorted(g) for g in groups] + [[c] for c in sorted(cases) if c not in grouped]
    units = sorted(units)
    rng = np.random.default_rng(seed)
    targets = {'train': n_train, 'val': n_val, 'test': n_test}
    parts = {k: [] for k in targets}
    for i in rng.permutation(len(units)):
        part = max(targets, key=lambda k: (targets[k] - len(parts[k])) / max(targets[k], 1))
        parts[part].extend(units[i])
    return {k: sorted(v) for k, v in parts.items()}


def nnunet_folds(cases: list[str], n_folds: int = 5, seed: int = 12345) -> list[dict]:
    '''nnU-Net's default cross-validation folds of ``cases``.

    The same folds as nnU-Net v1's ``do_split`` (nnunet 1.7.1,
    ``network_trainer.py``): the case names sorted, then scikit-learn's
    ``KFold(n_splits=5, shuffle=True, random_state=12345)``. KFold is written
    out here so scikit-learn isn't needed. The folds are by case, not by group,
    so rescaled copies of a case can be in training while it is in validation.
    '''
    keys = np.sort(np.asarray(cases))
    order = np.arange(len(keys))
    np.random.RandomState(seed).shuffle(order)
    sizes = np.full(n_folds, len(keys) // n_folds)
    sizes[:len(keys) % n_folds] += 1
    folds, start = [], 0
    for size in sizes:
        val = np.zeros(len(keys), bool)
        val[order[start:start + size]] = True
        start += size
        folds.append({'train': keys[~val].tolist(), 'val': keys[val].tolist()})
    return folds


def save_nnunet_fold(path: str | Path, cases: list[str], fold: int) -> dict:
    '''Write fold ``fold`` of :func:`nnunet_folds` as a split file for training.

    The held-out fold is both the validation and the test part, so the test
    scores are the cross-validation scores for this fold, as nnU-Net reports
    them. It is also used to pick the epoch kept, which nnU-Net doesn't do.
    '''
    f = nnunet_folds(cases)[fold]
    split = {'method': "nnU-Net's default 5-fold cross-validation (by case)", 'fold': fold,
             'subjects': {'train': f['train'], 'val': f['val'], 'test': f['val']}}
    Path(path).write_text(json.dumps(split, indent=1))
    return split['subjects']


# Version of the split method, stored in split.json. 1: random by subject
# (no version field). 2: random by group of cases that share a brain mask.
SPLIT_VERSION = 2
SPLIT_METHODS = {1: 'random by subject', 2: 'random by group of cases that share a brain mask'}


def save_split(path: str | Path, split: dict, seed: int, fractions) -> dict:
    '''Write ``split`` to ``path``, or check it against the split already there.

    A run trained on one split must never be scored on another, so an
    existing file that differs is refused, with one exception: a file written
    by an older split method (a lower ``version``, or none, which is version
    1) is replaced, after keeping a copy as ``split_v<old version>.json`` next
    to it. Returns what the file holds.
    '''
    path = Path(path)
    record = {'version': SPLIT_VERSION, 'method': SPLIT_METHODS[SPLIT_VERSION], 'seed': seed,
              'fractions': list(fractions), 'subjects': split}
    if path.exists():
        saved = json.loads(path.read_text())
        old = saved.get('version', 1)
        if old > SPLIT_VERSION:
            raise ValueError(f'{path} was written by a newer split method (version {old}); '
                             'update mri_segment')
        if old == SPLIT_VERSION:
            if saved['subjects'] != split:
                raise ValueError(f'{path} holds a different split from the same method '
                                 f'(version {old}), e.g. from another seed; runs may use it, so '
                                 'it is not replaced')
            print(f'{path} already holds this split (version {old})')
            return saved
        backup = path.with_name(f'split_v{old}.json')
        backup.write_text(path.read_text())
        print(f'{path} was written by split version {old} ({SPLIT_METHODS.get(old, "unknown")}); '
              f'replaced by version {SPLIT_VERSION} ({SPLIT_METHODS[SPLIT_VERSION]}). '
              f'The old file is kept as {backup.name}.')
    path.write_text(json.dumps(record, indent=1))
    return record


def region_masks(labels: np.ndarray) -> dict[str, np.ndarray]:
    '''Boolean masks of the BraTS regions (WT, TC, ET) for a label array.'''
    return {name: np.isin(labels, ids) for name, ids in REGIONS.items()}


def channel_stats(image: np.ndarray) -> dict:
    '''Mean and standard deviation of each channel over its non-zero voxels.

    Zero is the value outside the brain, and also where a channel's scan did
    not cover part of the brain (in some subjects FLAIR is 0 over the back of
    the brain while the other channels are not), so zeros are left out.
    '''
    mean, std = [], []
    for k in range(image.shape[-1]):
        v = image[..., k][image[..., k] != 0].astype(np.float64)
        mean.append(float(v.mean()) if v.size else 0.0)
        std.append(float(v.std()) if v.size > 1 and v.std() > 0 else 1.0)
    return {'mean': mean, 'std': std}


def to_local(cache: str | Path, out: str | Path, cases: list[str],
             max_tumor_voxels: int = 20000, seed: int = 0) -> Path:
    '''Unpack cached subjects into uncompressed arrays on local disk, for training.

    For each case writes ``<case>_image.npy`` (as stored: int16 here),
    ``<case>_labels.npy`` (uint8) and ``<case>_tumor.npz`` (for each tumor
    label present, the indices of up to ``max_tumor_voxels`` of its voxels,
    drawn at random, which the sampler uses to place crops on tumor). Writes
    ``stats.json`` with each case's per-channel mean and standard deviation
    (:func:`channel_stats`). Cases already unpacked are skipped. Prints
    progress with an estimate of the time left.

    The ``.npy`` files are read as memory maps, so only the crops being cut
    are read from disk.
    '''
    cache, out = Path(cache), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    stats_path = out / 'stats.json'
    stats = json.loads(stats_path.read_text()) if stats_path.exists() else {}
    todo = [c for c in cases if c not in stats or not (out / f'{c}_tumor.npz').exists()]
    print(f'{len(cases) - len(todo)} of {len(cases)} cases already on local disk; {len(todo)} to do')
    start = time.time()
    rng = np.random.default_rng(seed)
    for i, case in enumerate(todo):
        c = load_case(cache / f'{case}.npz')
        np.save(out / f'{case}_image.npy', c['image'])
        np.save(out / f'{case}_labels.npy', c['labels'])
        tumor = {}
        for label in range(1, len(LABELS)):
            idx = np.argwhere(c['labels'] == label)
            if len(idx) > max_tumor_voxels:
                idx = idx[rng.choice(len(idx), max_tumor_voxels, replace=False)]
            if len(idx):
                tumor[f'label{label}'] = idx.astype(np.int16)
        np.savez(out / f'{case}_tumor.npz', **tumor)
        stats[case] = channel_stats(c['image'])
        if (i + 1) % 20 == 0 or i + 1 == len(todo):
            stats_path.write_text(json.dumps(stats, indent=1))
            print(f'unpacked {i + 1} of {len(todo)}; {_eta(i + 1, len(todo), start)}', flush=True)
    stats_path.write_text(json.dumps(stats, indent=1))
    return out
