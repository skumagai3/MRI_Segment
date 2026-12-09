'''The BraTS 2021 adult glioma training data (1251 labelled cases).

Each case is four skull-stripped NIfTI volumes (T1, T1gd, T2, T2-FLAIR),
co-registered to the SRI24 template and resampled to 1 mm isotropic voxels,
and a label volume. The challenge labels are 1 necrotic tumor core (NCR),
2 peritumoral edema (ED) and 4 enhancing tumor (ET) (Baid et al. 2021,
arXiv:2107.02314). The challenge now distributes them on Synapse as the
BraTS 2023 adult glioma (BraTS-GLI) training data, which it cites to the
BraTS 2021 paper, with other file names. Both layouts are read here. In the
2023 layout ET is taken to be stored as 3; any unexpected label value is an
error, and notebook 04 prints the stored values of the first case before
caching. Whether the 2023 release holds exactly the 1251 cases of 2021 is
checked in notebook 04 against Synapse's id mapping.

The labels are renumbered to the order used for the Decathlon data in
:mod:`mri_segment.msd`, so the rest of the package works unchanged:

    0 background, 1 edema (ED), 2 necrotic tumor core (NCR), 3 enhancing tumor (ET)

The scored regions are the same under both numberings: whole tumor (all
tumor labels), tumor core (NCR and ET) and enhancing tumor (ET). Label 2 is
what the Decathlon calls non-enhancing tumor; since BraTS 2017 it holds the
necrotic and the non-enhancing tumor core together.

Licenses: the copy on The Cancer Imaging Archive (RSNA-ASNR-MICCAI-BraTS-2021,
DOI 10.7937/jc8x-9874) is CC BY 4.0; the challenge site on Synapse says BraTS
data are CC BY-NC unless otherwise indicated. Anyone using the data must cite
Baid et al. 2021 (arXiv:2107.02314), Menze et al. 2015 (IEEE TMI 34(10),
DOI 10.1109/TMI.2014.2377694) and Bakas et al. 2017 (Scientific Data 4:170117,
DOI 10.1038/sdata.2017.117).

Cropping, caching, the duplicate check by brain mask and the folds reuse
:mod:`mri_segment.msd`. This module adds what differs: reading the files,
the download from Synapse, and a check for copies that were processed
differently (:func:`fingerprints`).
'''

from __future__ import annotations

import json
import tarfile
import time
import zipfile
from pathlib import Path

import numpy as np

from . import msd
from .msd import _eta

CHANNELS = msd.CHANNELS          # FLAIR, T1w, T1gd, T2w, the order used for the Decathlon
LABELS = ('background', 'edema (ED)', 'necrotic tumor core (NCR)', 'enhancing tumor (ET)')
N_CASES = 1251

# File layouts. ``files`` gives the file name suffix of each channel, in the
# order of CHANNELS, and ``labels`` maps the stored label values to ours.
LAYOUTS = {
    'BraTS 2021': {'prefix': 'BraTS2021_', 'files': ('_flair', '_t1', '_t1ce', '_t2'), 'seg': '_seg',
                   'labels': {1: 2, 2: 1, 4: 3}},
    'BraTS 2023': {'prefix': 'BraTS-GLI-', 'files': ('-t2f', '-t1n', '-t1c', '-t2w'), 'seg': '-seg',
                   'labels': {1: 2, 2: 1, 3: 3}},
}

# Synapse ids of the BraTS 2023 adult glioma (BraTS-GLI) training data and of
# the file that maps its case ids to earlier BraTS ids (Synapse project
# syn51156910, folder Data/BraTS-GLI, syn51514105).
SYNAPSE_TRAINING = 'syn51514132'     # ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData.zip
SYNAPSE_MAPPING = 'syn51615438'      # BraTS2023_2017_GLI_Mapping.xlsx


def layout(case: str) -> dict:
    '''The file layout a case id belongs to (see ``LAYOUTS``).'''
    for name, spec in LAYOUTS.items():
        if case.startswith(spec['prefix']):
            return dict(spec, name=name)
    raise ValueError(f'{case}: not a BraTS 2021 or BraTS 2023 adult glioma case id')


class SynapseLoginError(RuntimeError):
    '''Synapse refused the access token, or none was given.'''


LOGIN_HELP = ('Check the Synapse token: it must be a Personal Access Token (synapse.org, Account '
              'Settings, Personal Access Tokens; the long string shown once when it is created, not '
              'its name or an old API key) with View and Download ticked, stored in Colab secrets '
              'as SYNAPSE_TOKEN with notebook access switched on.')


def download(entity: str, folder: str | Path, token: str) -> Path:
    '''Download a Synapse file into ``folder``, unless a file of the same name and size is there.

    ``token`` is a Synapse personal access token; spaces and line breaks
    around it are removed. The account must have accepted the data's terms of
    use on the Synapse site first. A refused token raises
    :class:`SynapseLoginError`. The Synapse client prints its own progress.
    '''
    import synapseclient
    token = (token or '').strip()
    if not token:
        raise SynapseLoginError('No Synapse token given. ' + LOGIN_HELP)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    syn = synapseclient.Synapse(silent=True)
    try:
        syn.login(authToken=token)
    except Exception as error:
        raise SynapseLoginError(f'Synapse refused the login ({type(error).__name__}: {error}). '
                                + LOGIN_HELP) from error
    info = syn.get(entity, downloadFile=False)
    size = int(info._file_handle['contentSize'])
    path = folder / info.name
    if path.exists() and path.stat().st_size == size:
        print(f'{path.name} already downloaded ({size / 1e9:.2f} GB)')
        return path
    print(f'downloading {info.name} ({size / 1e9:.2f} GB) to {folder}')
    start = time.time()
    got = syn.get(entity, downloadLocation=str(folder), ifcollision='overwrite.local')
    print(f'done in {(time.time() - start) / 60:.1f} min')
    return Path(got.path)


def extract(archive: str | Path, folder: str | Path) -> Path:
    '''Unpack a .zip or .tar archive into ``folder``, unless the cases are already there.

    Returns the folder that holds the case folders (see :func:`find_cases`).
    '''
    folder = Path(folder)
    try:
        task, cases = find_cases(folder)
        if len(cases) >= N_CASES:
            print(f'already extracted: {len(cases)} cases in {task}')
            return task
    except FileNotFoundError:
        pass
    start = time.time()
    archive = Path(archive)
    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as z:     # zipfile drops absolute paths and '..' itself
            members = [m for m in z.namelist() if not Path(m).name.startswith('._')]
            z.extractall(folder, members=members)
    else:
        with tarfile.open(archive) as t:
            members = [m for m in t.getmembers() if not Path(m.name).name.startswith('._')]
            kwargs = {'filter': 'data'} if hasattr(tarfile, 'data_filter') else {}
            t.extractall(folder, members=members, **kwargs)
    print(f'extracted {len(members)} files in {(time.time() - start) / 60:.1f} min')
    return find_cases(folder)[0]


def find_cases(folder: str | Path) -> tuple[Path, list[str]]:
    '''The folder holding the case folders, and the sorted case ids.

    A case folder is one named after its case id that holds a label file
    named ``<case id><seg suffix>.nii.gz``. All of them must sit in the same folder.
    '''
    found = {}
    for seg in Path(folder).rglob('*seg.nii.gz'):
        case = seg.parent.name
        try:
            spec = layout(case)
        except ValueError:
            continue
        if seg.name == f'{case}{spec["seg"]}.nii.gz':
            found[case] = seg.parent.parent
    if not found:
        raise FileNotFoundError(f'no BraTS case folders under {folder}')
    parents = set(found.values())
    if len(parents) > 1:
        raise ValueError(f'case folders are in more than one place: {sorted(map(str, parents))}')
    return parents.pop(), sorted(found)


def raw_label_values(task: str | Path, case: str) -> list[int]:
    '''The label values stored in a case's label file, before renumbering.'''
    import nibabel as nib
    spec = layout(case)
    y = np.asarray(nib.load(Path(task) / case / f'{case}{spec["seg"]}.nii.gz').dataobj)
    return sorted(int(v) for v in np.unique(y))


def stored_labels(layout: str = 'BraTS 2021') -> dict[int, int]:
    '''Our label numbers mapped back to those a layout stores, e.g. ET 3 -> 4 for BraTS 2021.'''
    return {ours: stored for stored, ours in LAYOUTS[layout]['labels'].items()}


def remap_labels(y: np.ndarray, mapping: dict[int, int], case: str = '') -> np.ndarray:
    '''Renumber stored labels with ``mapping``; any value not in it (other than 0) is an error.'''
    values = set(int(v) for v in np.unique(y))
    unknown = values - {0} - set(mapping)
    if unknown:
        raise ValueError(f'{case}: unexpected label values {sorted(unknown)}')
    out = np.zeros(y.shape, np.uint8)
    for stored, ours in mapping.items():
        out[y == stored] = ours
    return out


def read_case(task: str | Path, case: str):
    '''Image (x, y, z, 4) as float32 in the order of CHANNELS, labels (x, y, z)
    as uint8 in our numbering (see the module docstring), and the 4x4 affine.

    Checks that the five files have the same shape and affine. Has the same
    form as :func:`mri_segment.msd.read_case`, so it can be passed as ``read``
    to :func:`mri_segment.msd.cache_all`.
    '''
    import nibabel as nib
    spec = layout(case)
    folder = Path(task) / case
    images = [nib.load(folder / f'{case}{s}.nii.gz') for s in spec['files']]
    label = nib.load(folder / f'{case}{spec["seg"]}.nii.gz')
    for img, s in zip(images, spec['files']):
        if img.shape != label.shape:
            raise ValueError(f'{case}{s}: shape {img.shape}, labels {label.shape}')
        if not np.allclose(img.affine, label.affine, atol=1e-4):
            raise ValueError(f'{case}{s}: affine differs from the labels\'')
    x = np.stack([np.asarray(img.dataobj, dtype=np.float32) for img in images], axis=-1)
    y = remap_labels(np.asarray(label.dataobj), spec['labels'], case)
    return x, y, label.affine


def read_mapping(path: str | Path) -> tuple[list[str], list[list]]:
    '''Header and rows of the first sheet of an .xlsx file, e.g. the id mapping from Synapse.'''
    from openpyxl import load_workbook
    sheet = load_workbook(path, read_only=True, data_only=True).worksheets[0]
    rows = [list(r) for r in sheet.iter_rows(values_only=True)]
    return [str(h) for h in rows[0]], rows[1:]


def block_means(a: np.ndarray, n: int) -> np.ndarray:
    '''Means of ``a`` over an n x n x n grid of nearly equal blocks.'''
    for axis in range(3):
        edges = np.linspace(0, a.shape[axis], n + 1).round().astype(int)
        if np.any(np.diff(edges) == 0):
            raise ValueError(f'axis {axis} has {a.shape[axis]} voxels, fewer than {n} blocks')
        sums = np.add.reduceat(a, edges[:-1], axis=axis)
        shape = [1, 1, 1]
        shape[axis] = n
        a = sums / np.diff(edges).reshape(shape)
    return a


def fingerprint(image: np.ndarray, n: int = 16, channel: int = 0) -> np.ndarray:
    '''One channel (FLAIR by default) of a brain-cropped image as n^3 block means,
    shifted to mean 0 and scaled to unit length.

    The dot product of two fingerprints is then the Pearson correlation of
    their block means, which does not change if a channel's intensities are
    rescaled. Two copies of a scan that were cropped or processed slightly
    differently still give a correlation near 1, which an exact comparison
    of brain masks (:func:`mri_segment.msd.case_groups`) would miss. Two
    different patients give lower values, but how much lower has to be seen
    in the data.
    '''
    f = block_means(image[..., channel].astype(np.float64), n).ravel()
    f -= f.mean()
    norm = np.linalg.norm(f)
    return (f / norm if norm > 0 else f).astype(np.float32)


def fingerprints(cache: str | Path, cases: list[str], n: int = 16) -> np.ndarray:
    '''Fingerprints (:func:`fingerprint`) of the cached cases, one row each.

    Saved to ``cache/fingerprints_<n>.npz`` and reused. Prints progress with
    an estimate of the time left.
    '''
    cache = Path(cache)
    path = cache / f'fingerprints_{n}.npz'
    have = {}
    if path.exists():
        with np.load(path) as f:
            have = dict(zip(f['cases'].tolist(), f['fingerprints']))
    todo = [c for c in cases if c not in have]
    print(f'{len(cases) - len(todo)} of {len(cases)} fingerprints already computed; {len(todo)} to do')
    start = time.time()
    for i, case in enumerate(todo):
        with msd.open_npz(cache / f'{case}.npz') as f:
            have[case] = fingerprint(f['image'], n)
        if (i + 1) % 100 == 0 or i + 1 == len(todo):
            keys = sorted(have)
            np.savez(path, cases=np.array(keys), fingerprints=np.stack([have[k] for k in keys]))
            print(f'fingerprinted {i + 1} of {len(todo)}; {_eta(i + 1, len(todo), start)}', flush=True)
    return np.stack([have[c] for c in cases])


def similar_pairs(prints: np.ndarray, cases: list[str], threshold: float) -> tuple[list, np.ndarray]:
    '''Pairs of cases whose fingerprints correlate at ``threshold`` or more,
    most similar first, and each case's highest correlation with any other case.
    '''
    r = prints.astype(np.float64) @ prints.T.astype(np.float64)
    np.fill_diagonal(r, -np.inf)
    best = r.max(1)
    i, j = np.nonzero(np.triu(r >= threshold, 1))
    pairs = sorted(((cases[a], cases[b], float(r[a, b])) for a, b in zip(i, j)), key=lambda p: -p[2])
    return pairs, best


def ids_2021(header: list[str], rows: list[list], cases: list[str]) -> dict[str, str]:
    '''BraTS 2021 id of each case, from the mapping read by :func:`read_mapping`.

    The mapping has a column ``BraTS2023`` (the case ids of this release) and
    a column ``BraTS2021``. A case missing from it, or without a 2021 id, is
    an error.
    '''
    names = [str(h).strip() for h in header]
    new, old = names.index('BraTS2023'), names.index('BraTS2021')
    mapping = {str(r[new]).strip(): str(r[old]).strip() for r in rows
               if len(r) > max(new, old) and r[new] is not None and r[old] is not None}
    missing = [c for c in cases if not mapping.get(c, '').startswith('BraTS2021_')]
    if missing:
        raise ValueError(f'{len(missing)} cases have no BraTS 2021 id in the mapping, e.g. {missing[:3]}')
    return {c: mapping[c] for c in cases}


def patient(case: str) -> str:
    '''The patient part of a BraTS 2023 case id: ``BraTS-GLI-00097-001`` -> ``00097``.

    The last part of the id numbers the scans of that patient (``000``,
    ``001``). That is how the ids read; the challenge pages read for this
    project do not state it.
    '''
    return case.split('-')[2]


def save_folds(path: str | Path, cases: list[str], sort_by: dict[str, str] | None = None) -> list[dict]:
    '''Write nnU-Net's default 5 folds of ``cases`` (:func:`mri_segment.msd.nnunet_folds`) to ``path``.

    nnU-Net sorts the case ids before shuffling, so the folds depend on the
    names. With ``sort_by`` (e.g. :func:`ids_2021`), the folds are made on
    those names, as nnU-Net would make them on a copy of the data named that
    way, and saved under the names of ``cases``.

    If the file is already there, it is checked against the folds instead,
    and a difference is an error: runs may already use the saved folds. The
    one exception is a file made with other sort names (its ``sorted_by``
    differs), which is renamed ``folds_sorted_by_<name>.json`` and kept.
    '''
    path = Path(path)
    sorted_by = 'BraTS2021 id' if sort_by is not None else 'case id'
    if sort_by is not None:
        back = {sort_by[c]: c for c in cases}
        if len(back) != len(cases):
            raise ValueError('two cases have the same sort name')
        folds = [{part: sorted(back[k] for k in f[part]) for part in ('train', 'val')}
                 for f in msd.nnunet_folds(list(back))]
    else:
        folds = msd.nnunet_folds(cases)
    record = {'method': "nnU-Net's default 5-fold cross-validation (by case): case ids sorted, "
                        'KFold(n_splits=5, shuffle=True, random_state=12345)',
              'sorted_by': sorted_by,
              'folds': folds}
    if path.exists():
        saved = json.loads(path.read_text())
        old = saved.get('sorted_by', 'case id')
        if old != sorted_by:
            moved = path.with_name(f'{path.stem}_sorted_by_{old.replace(" ", "_")}{path.suffix}')
            path.rename(moved)
            print(f'{path.name} held folds sorted by {old}; kept as {moved.name}')
        elif saved['folds'] != folds:
            raise ValueError(f'{path} holds different folds; runs may use them, so it is not replaced')
        else:
            print(f'{path} already holds these folds')
            return saved['folds']
    path.write_text(json.dumps(record, indent=1))
    return folds


def save_fold_split(path: str | Path, folds_path: str | Path, fold: int, val_fraction: float = 0.05,
                    seed: int = 0) -> dict:
    '''Write the training split of fold ``fold`` (from :func:`save_folds`) to ``path``.

    The held-out cases of the fold are the test subjects. A share
    ``val_fraction`` of its training cases (at least that many, rounded up
    to whole patients) is set aside as validation subjects, which pick the
    epoch kept and stop training early; the rest are the training subjects.
    The validation cases are drawn by patient (:func:`patient`), so the two
    scans of a patient are both in training or both in validation. The held-out
    cases are never used for these choices.

    If the file is already there, it is checked against this split instead,
    and a difference is an error: runs may already use it.
    '''
    folds = json.loads(Path(folds_path).read_text())['folds']
    train, test = list(folds[fold]['train']), list(folds[fold]['val'])
    by_patient: dict[str, list[str]] = {}
    for c in train:
        by_patient.setdefault(patient(c), []).append(c)
    order = np.random.default_rng(seed).permutation(sorted(by_patient))
    want, val = int(np.ceil(val_fraction * len(train))), []
    for p in order:
        if len(val) >= want:
            break
        val += by_patient[p]
    val_set = set(val)
    subjects = {'train': [c for c in train if c not in val_set], 'val': sorted(val), 'test': test}
    record = {'method': f'fold {fold} of folds.json; validation: {val_fraction:g} of the training cases, '
                        f'drawn by patient (seed {seed}); test: the held-out cases',
              'fold': fold, 'subjects': subjects}
    path = Path(path)
    if path.exists():
        saved = json.loads(path.read_text())
        if saved['subjects'] != subjects:
            raise ValueError(f'{path} holds a different split; runs may use it, so it is not replaced')
        return saved['subjects']
    path.write_text(json.dumps(record, indent=1))
    return subjects
