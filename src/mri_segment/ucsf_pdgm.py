'''The UCSF-PDGM data, as an external test set for models trained on BraTS 2021.

The University of California San Francisco Preoperative Diffuse Glioma MRI
dataset (UCSF-PDGM; Calabrese et al. 2022, Radiology: Artificial
Intelligence 4(6):e220058, arXiv:2109.00356) holds preoperative 3 T MRI of
495 adults with WHO grade 2 to 4 diffuse gliomas (501 scans; six are
follow-up scans of patients already in it, named with a ``_FU<days>d``
suffix since version 3). It is on The Cancer Imaging Archive (TCIA,
DOI 10.7937/tcia.bdgf-8v37) under CC BY 4.0. TCIA's data usage policy asks
users to cite the dataset, the paper above and TCIA itself (Clark et al.
2013, Journal of Digital Imaging 26(6):1045, DOI 10.1007/s10278-013-9622-7).

What differs from BraTS 2021 (:mod:`mri_segment.brats21`):

- Space. Each contrast was registered with ANTs and resampled to the 1 mm
  isotropic space of that patient's own T2-FLAIR scan, then skull-stripped
  (the paper, section 2.5). BraTS 2021 is co-registered to the SRI24
  template instead, so here the head's position and angle vary from
  patient to patient. Nothing is resampled or registered here. The volumes
  are only reoriented (axes swapped or flipped, :func:`reorient`) to the
  axis directions of the BraTS 2021 files, since the model was trained with
  that axis order and flips but no rotations.
- Labels. The tumor segmentations were made by an ensemble of BraTS
  algorithms and corrected by hand (the paper, section 2.6), with the BraTS
  label values 1 (necrotic or non-enhancing tumor core), 2 (edema or FLAIR
  abnormality) and 4 (enhancing tumor). They are renumbered as in
  :mod:`mri_segment.brats21`. TCIA's version 2 fixed "integer rounding
  errors" in these files, so stored values are rounded, and any that are
  not within 0.001 of a whole number, or are not 0, 1, 2 or 4, are an error.
- Grades. BraTS 2021's UCSF cases are all WHO grade 4. The cases not in
  BraTS 2021 include the dataset's grade 2 and 3 tumors, many of which do
  not enhance, so their references often have no enhancing tumor.

Overlap with BraTS 2021. Since version 2, TCIA's metadata table has a
``BraTS21 ID`` column giving each scan's BraTS 2021 id where it was part of
that challenge, which TCIA says the challenge organizers confirmed. A
patient counts as in BraTS 2021 if any of their scans has an id
(:func:`select_test_cases`); the test cases are the first (non-follow-up)
scans of all other patients. The images themselves are not compared, since
the two datasets store them in different spaces.

The files used are the four structural contrasts and the tumor
segmentation, not the ``_bias`` versions also in the release (whether
BraTS 2021's released intensities were bias-corrected is not known here).
TCIA distributes the images as one IBM Aspera package; :func:`select_files`
picks the needed files from a listing of it, so the rest (about 142 GB in
all, mostly diffusion and perfusion data) is never downloaded.
'''

from __future__ import annotations

import csv
import json
import re
import shutil
import time
from pathlib import Path

import numpy as np

from . import msd
from .brats21 import remap_labels
from .msd import _eta

METADATA_URL = 'https://www.cancerimagingarchive.net/wp-content/uploads/UCSF-PDGM-metadata_v5.csv'
# SHA-256 of the version 5 metadata file, as given by an independent audit
# of the overlap (github.com/noureen83/ucsf-brats-overlap-audit, README).
METADATA_SHA256 = 'afc1c23a0eb0597b56e603741e72f2308b4860281187cd3808e05b7a0116fd78'

# TCIA's public link to the image package (images and annotations, NIfTI,
# version 5), as given by the download button on the collection page
# (www.cancerimagingarchive.net/collection/ucsf-pdgm/). No account is needed.
PACKAGE_LINK = ('https://faspex.cancerimagingarchive.net/aspera/faspex?context=eyJyZXNvdXJ'
                'jZSI6InBhY2thZ2VzIiwidHlwZSI6ImV4dGVybmFsX2Rvd25sb2FkX3BhY2thZ2UiLCJpZCI6IjEwNjUiLCJwYXNzY29kZSI6IjYxZmRlZDkzYzYzM2JhODIxNWYwZjBjMDU2YWRiNjk3Y2IwOTM4MDIiLCJwYWNrYWdlX2lkIjoiMTA2NSIsImVtYWlsIjoiaGVscEBjYW5jZXJpbWFnaW5nYXJjaGl2ZS5uZXQifQ==')

# File name suffixes, in the order of msd.CHANNELS (FLAIR, T1w, T1gd, T2w), then the labels.
FILES = ('FLAIR', 'T1', 'T1c', 'T2')
SEG = 'tumor_segmentation'
LABELS = {1: 2, 2: 1, 4: 3}        # stored BraTS values -> ours (see mri_segment.brats21)

ID_COLUMN = 'ID'
BRATS_COLUMN = 'BraTS21 ID'
COHORT_COLUMN = 'BraTS21 Segmentation Cohort'
GRADE_COLUMN = 'WHO CNS Grade'
MISSING = {'', 'unknown', 'indeterminate', 'nan', 'na', 'n/a', 'none'}

_SCAN = re.compile(r'UCSF-PDGM-0*(\d+)(_FU\d+d)?', re.IGNORECASE)
_FILE = re.compile(r'^UCSF-PDGM-0*(\d+)(_FU\d+d)?_(' + '|'.join(FILES + (SEG,)) + r')\.nii(\.gz)?$',
                   re.IGNORECASE)


def case_id(name: str) -> str:
    '''Our id of a scan, from the metadata's ``UCSF-PDGM-004`` or a file name's
    ``UCSF-PDGM-0004``: ``UCSF-PDGM-0004``, or ``UCSF-PDGM-0429_FU003d`` for a follow-up.'''
    m = _SCAN.search(name)
    if not m:
        raise ValueError(f'{name!r}: not a UCSF-PDGM scan id')
    return f'UCSF-PDGM-{int(m.group(1)):04d}' + (m.group(2) or '')


def patient(case: str) -> int:
    '''The patient number of a scan id (follow-ups share their patient's number).'''
    return int(_SCAN.search(case).group(1))


def is_follow_up(case: str) -> bool:
    return bool(_SCAN.search(case).group(2))


def brats_id(value) -> str | None:
    '''A ``BraTS21 ID`` value as ``BraTS2021_nnnnn``, or None where there is none.'''
    text = str(value if value is not None else '').strip()
    if text.lower() in MISSING:
        return None
    m = re.search(r'(\d{5})', text)
    if not m:
        raise ValueError(f'{value!r}: not a BraTS 2021 id')
    return f'BraTS2021_{m.group(1)}'


def read_metadata(path: str | Path) -> list[dict]:
    '''Rows of TCIA's metadata table, as dicts keyed by its column names.'''
    with open(path, newline='', encoding='utf-8-sig') as f:
        return [{k.strip(): (v or '').strip() for k, v in row.items() if k} for row in csv.DictReader(f)]


def sha256(path: str | Path) -> str:
    import hashlib
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def select_test_cases(rows: list[dict], ours: set[str] | None = None) -> dict:
    '''The external test cases, and counts that show how they were chosen.

    A patient is linked to BraTS 2021 if any of their scans has a
    ``BraTS21 ID``. The test cases are the first scan of each patient that
    is not linked (follow-ups are left out, so each patient counts once).
    ``ours`` is the set of BraTS 2021 ids our models were trained on (the
    1251 training cases); the counts then say how many linked ids are among
    them. Returns ``test`` (sorted case ids), ``linked`` (case id -> BraTS
    2021 id, for every scan with one) and ``counts``.
    '''
    scans: dict[int, list[str]] = {}
    linked: dict[str, str] = {}
    cohort: dict[str, str] = {}
    for row in rows:
        case = case_id(row[ID_COLUMN])
        scans.setdefault(patient(case), []).append(case)
        b = brats_id(row.get(BRATS_COLUMN))
        if b:
            linked[case] = b
            cohort[case] = row.get(COHORT_COLUMN, '') or 'not given'
    linked_patients = {patient(c) for c in linked}
    test = sorted(c for p, cs in scans.items() if p not in linked_patients
                  for c in cs if not is_follow_up(c))
    no_baseline = sorted(p for p, cs in scans.items() if p not in linked_patients
                         and all(is_follow_up(c) for c in cs))
    counts = {
        'scans': len(rows),
        'patients': len(scans),
        'follow_up_scans': sum(is_follow_up(c) for cs in scans.values() for c in cs),
        'scans_with_brats_id': len(linked),
        'distinct_brats_ids': len(set(linked.values())),
        'linked_patients': len(linked_patients),
        'linked_patients_by_cohort': _count({patient(c): cohort[c] for c in sorted(linked)}.values()),
        'patients_with_two_brats_ids': sum(len({linked[c] for c in cs if c in linked}) > 1
                                           for cs in scans.values()),
        'unlinked_patients': len(scans) - len(linked_patients),
        'unlinked_patients_without_first_scan': no_baseline,
        'test_cases': len(test),
    }
    if ours is not None:
        ids = set(linked.values())
        counts['brats_ids_in_our_training_cases'] = len(ids & ours)
        counts['brats_ids_not_in_our_training_cases'] = len(ids - ours)
    return {'test': test, 'linked': linked, 'counts': counts}


def _count(values) -> dict:
    out: dict = {}
    for v in values:
        out[v] = out.get(v, 0) + 1
    return dict(sorted(out.items()))


def clinical(rows: list[dict], cases: list[str], columns=(GRADE_COLUMN, 'IDH')) -> dict[str, dict]:
    '''Selected metadata columns for each case (as stored, as text).'''
    by_case = {case_id(r[ID_COLUMN]): r for r in rows}
    return {c: {k: by_case[c].get(k, '') for k in columns} for c in cases}


def select_files(listing: list[str], cases: list[str]) -> tuple[dict[str, dict[str, str]], dict[str, list[str]]]:
    '''The package paths of each case's four contrasts and tumor segmentation.

    ``listing`` holds the paths of the files in TCIA's package. A file is
    taken by its name alone (``UCSF-PDGM-0004_FLAIR.nii.gz`` and so on, the
    zero padding of the number not mattering), so the folder layout of the
    package does not matter, and ``_bias`` files and other contrasts are
    never matched. Returns the paths found (case -> {suffix: path}) and what
    is missing or found more than once (case -> list of problems).
    '''
    wanted = set(cases)
    found: dict[str, dict[str, list[str]]] = {c: {} for c in cases}
    for path in listing:
        m = _FILE.match(Path(path).name)
        if not m:
            continue
        case = f'UCSF-PDGM-{int(m.group(1)):04d}' + (m.group(2) or '')
        if case not in wanted:
            continue
        suffix = next(s for s in FILES + (SEG,) if s.lower() == m.group(3).lower())
        found[case].setdefault(suffix, []).append(path)
    paths, problems = {}, {}
    for case in cases:
        issues = [f'no {s} file' for s in FILES + (SEG,) if s not in found[case]]
        issues += [f'{len(v)} {s} files' for s, v in found[case].items() if len(v) > 1]
        if issues:
            problems[case] = issues
        else:
            paths[case] = {s: v[0] for s, v in found[case].items()}
    return paths, problems


def organize(downloaded: str | Path, raw: str | Path, cases: list[str]) -> list[str]:
    '''Move each case's downloaded files to ``raw/<case>/<case>_<suffix>.nii.gz``.

    The files are found by name anywhere under ``downloaded``. Returns the
    cases that now have all five files in ``raw``.
    '''
    raw = Path(raw)
    for p in Path(downloaded).rglob('*.nii*'):
        m = _FILE.match(p.name)
        if not m:
            continue
        case = f'UCSF-PDGM-{int(m.group(1)):04d}' + (m.group(2) or '')
        suffix = next(s for s in FILES + (SEG,) if s.lower() == m.group(3).lower())
        ext = '.nii.gz' if p.name.endswith('.gz') else '.nii'
        (raw / case).mkdir(parents=True, exist_ok=True)
        shutil.move(str(p), raw / case / f'{case}_{suffix}{ext}')
    return [c for c in cases if _case_files(raw, c) is not None]


def _case_files(raw: Path, case: str) -> list[Path] | None:
    out = []
    for s in FILES + (SEG,):
        hits = [raw / case / f'{case}_{s}{e}' for e in ('.nii.gz', '.nii')]
        hit = next((h for h in hits if h.exists()), None)
        if hit is None:
            return None
        out.append(hit)
    return out


def axcodes(affine: np.ndarray) -> tuple[str, str, str]:
    '''Axis direction codes of an affine, e.g. ``('L', 'P', 'S')`` (nibabel's ``aff2axcodes``).'''
    import nibabel as nib
    return tuple(nib.aff2axcodes(affine))


def reorient(arrays: list[np.ndarray], affine: np.ndarray, target: tuple[str, str, str]):
    '''Swap and flip the first three axes of each array so the image has the
    axis directions ``target`` (e.g. the BraTS files' axcodes), and return
    the arrays with the matching affine. Only whole-voxel rearrangements, no
    resampling: the world position of every voxel is unchanged.
    '''
    import nibabel.orientations as no
    current = no.io_orientation(affine)
    transform = no.ornt_transform(current, no.axcodes2ornt(target))
    shape = arrays[0].shape[:3]
    out = [no.apply_orientation(a, transform) for a in arrays]
    new_affine = affine @ no.inv_ornt_aff(transform, shape)
    return [np.ascontiguousarray(a) for a in out], new_affine


def raw_label_values(raw: str | Path, case: str) -> list[float]:
    '''Distinct values stored in a case's tumor segmentation file, before rounding.'''
    import nibabel as nib
    y = np.asarray(nib.load(_case_files(Path(raw), case)[-1]).dataobj)
    return sorted(float(v) for v in np.unique(y))


def read_case(raw: str | Path, case: str, target: tuple[str, str, str] | None = None):
    '''Image (x, y, z, 4) as float32 in the order of ``msd.CHANNELS``, labels
    (x, y, z) as uint8 in our numbering, and the 4x4 affine, reoriented to
    the axis directions ``target`` when given.

    Checks that the five files have the same shape and affine. Has the form
    of :func:`mri_segment.msd.read_case` (with ``target`` bound, e.g. by
    ``functools.partial``), so it can be passed as ``read`` to
    :func:`mri_segment.msd.preprocess`.
    '''
    import nibabel as nib
    files = _case_files(Path(raw), case)
    if files is None:
        raise FileNotFoundError(f'{case}: not all five files are in {Path(raw) / case}')
    images = [nib.load(f) for f in files[:-1]]
    label = nib.load(files[-1])
    for img, s in zip(images, FILES):
        if img.shape != label.shape:
            raise ValueError(f'{case}_{s}: shape {img.shape}, labels {label.shape}')
        if not np.allclose(img.affine, label.affine, atol=1e-4):
            raise ValueError(f'{case}_{s}: affine differs from the labels\'')
    x = np.stack([np.asarray(img.dataobj, dtype=np.float32) for img in images], axis=-1)
    stored = np.asarray(label.dataobj, dtype=np.float32)
    rounded = np.rint(stored)
    off = float(np.abs(stored - rounded).max()) if stored.size else 0.0
    if off > 1e-3:
        raise ValueError(f'{case}: label values up to {off:.3g} from a whole number')
    y = remap_labels(rounded.astype(np.int16), LABELS, case)
    affine = label.affine
    if target is not None:
        (x, y), affine = reorient([x, y], affine, tuple(target))
    return x, y, affine


def cache_cases(raw: str | Path, folder: str | Path, cases: list[str],
                target: tuple[str, str, str] | None = None) -> tuple[list[str], dict[str, str]]:
    '''Preprocess each case (``msd.preprocess`` with :func:`read_case`) into
    ``folder/<case>.npz``, skipping those already there.

    Unlike ``msd.cache_all``, a case that fails (a missing file, unexpected
    labels) is reported and skipped, and the rest go on. A few cases have
    tumor labels outside the bounding box of the skull-stripped images; for
    those the box is widened to hold the labels (``msd.preprocess`` with
    ``labels_outside_box='extend'``), so no label is cropped, and the number
    of labelled voxels outside the brain is kept in ``labelled_outside_brain``
    and printed. Also records each case's original axcodes and voxel size in
    ``folder/orientation.json``. Adds the cases cached, and any other case
    in ``folder`` it lacks, to ``folder/subjects.json`` (as ``msd.cache_all``
    writes it), keeping the entries of earlier calls, so the cases can be
    cached a few at a time. Returns the cases of
    ``cases`` that are cached and the failures (case -> message).
    '''
    import nibabel as nib
    from functools import partial
    raw, folder = Path(raw), Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    orient_path = folder / 'orientation.json'
    orient = json.loads(orient_path.read_text()) if orient_path.exists() else {}
    todo = [c for c in cases if not (folder / f'{c}.npz').exists()]
    print(f'{len(cases) - len(todo)} of {len(cases)} cases already cached; {len(todo)} to do')
    failures = {}
    start = time.time()
    read = partial(read_case, target=target)
    for i, case in enumerate(todo):
        try:
            files = _case_files(raw, case)
            if files is not None:
                header = nib.load(files[-1])
                orient[case] = {'axcodes': list(axcodes(header.affine)),
                                'voxel_mm': [float(z) for z in header.header.get_zooms()[:3]],
                                'shape': list(header.shape[:3])}
            c = msd.preprocess(raw, case, read, labels_outside_box='extend')
            if c['labelled_outside_brain']:
                print(f'CHECK: {case}: {c["labelled_outside_brain"]} labelled voxels outside the brain '
                      '(all four images 0 there); kept and scored')
            msd.save_case(c, folder / f'{case}.npz')
        except (ValueError, FileNotFoundError) as error:
            failures[case] = str(error)
            print(f'CHECK: {case} not cached: {error}')
        if (i + 1) % 10 == 0 or i + 1 == len(todo):
            print(f'cached {i + 1} of {len(todo)}; {_eta(i + 1, len(todo), start)}', flush=True)
    orient_path.write_text(json.dumps(orient, indent=1))
    cached = [c for c in cases if (folder / f'{c}.npz').exists()]
    summary_path = folder / 'subjects.json'
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    on_disk = sorted(p.name[:-4] for p in folder.glob('*.npz') if '.tmp' not in p.name)
    for case in [c for c in on_disk if c not in summary or c in cached]:
        with msd.open_npz(folder / f'{case}.npz') as f:
            summary[case] = {'shape': f['shape'].tolist(), 'box': f['box'].tolist(),
                             'cropped_shape': list(f['labels'].shape),
                             'label_counts': f['label_counts'].tolist(),
                             'brain_voxels': int(f['brain_voxels']),
                             'labelled_outside_brain': int(f['labelled_outside_brain'])}
    summary_path.write_text(json.dumps(dict(sorted(summary.items())), indent=1))
    return cached, failures


# Downloading with IBM's Aspera command line client (ascli), as in TCIA's own
# notebook (github.com/kirbyju/TCIA_Notebooks, TCIA_Aspera_CLI_Downloads.ipynb):
# ``ascli faspex5 packages browse --url=<link>`` lists a package and
# ``ascli faspex5 packages receive --url=<link> <path> ...`` fetches single files.

def browse_command(link: str, ascli: str = 'ascli') -> list[str]:
    '''The command that lists every file in the package, as JSON.'''
    return [ascli, '--format=json', 'faspex5', 'packages', 'browse',
            '--query=@json:{"recursive":true}', f'--url={link}']


def receive_command(link: str, paths: list[str], folder: str | Path, ascli: str = 'ascli') -> list[str]:
    '''The command that downloads these package paths into ``folder``.'''
    if any(not p or p.startswith(('-', '@')) for p in paths):
        raise ValueError('package paths must not be empty or start with - or @')
    return [ascli, 'faspex5', 'packages', 'receive', f'--url={link}', f'--to-folder={folder}', *paths]


def parse_listing(text: str) -> list[str]:
    '''File paths from the JSON that :func:`browse_command` prints.

    Each entry is expected to be an object with the path under ``path``
    (or ``name``) and, for folders, a ``type`` of ``directory`` or
    ``folder``; folders are left out.
    '''
    start = text.find('[')
    entries = json.loads(text[start:]) if start >= 0 else []
    paths = []
    for e in entries:
        if not isinstance(e, dict):
            continue
        if str(e.get('type', 'file')).lower() in ('directory', 'folder', 'dir'):
            continue
        p = e.get('path') or e.get('name')
        if p:
            paths.append(str(p))
    return paths
