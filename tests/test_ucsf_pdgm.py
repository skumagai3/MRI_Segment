import json

import nibabel as nib
import numpy as np
import pytest

from mri_segment import msd, ucsf_pdgm as u


def test_case_ids():
    assert u.case_id('UCSF-PDGM-004') == u.case_id('UCSF-PDGM-0004') == 'UCSF-PDGM-0004'
    assert u.case_id('UCSF-PDGM-0429_FU003d') == 'UCSF-PDGM-0429_FU003d'
    assert u.case_id('/x/UCSF-PDGM-0429_FU003d_nifti') == 'UCSF-PDGM-0429_FU003d'
    assert u.patient('UCSF-PDGM-0429_FU003d') == u.patient('UCSF-PDGM-0429') == 429
    assert u.is_follow_up('UCSF-PDGM-0429_FU003d') and not u.is_follow_up('UCSF-PDGM-0429')
    with pytest.raises(ValueError):
        u.case_id('BraTS2021_00001')


def test_brats_id():
    assert u.brats_id('BraTS2021_00097') == u.brats_id('97'.zfill(5)) == 'BraTS2021_00097'
    for missing in ('', ' ', 'unknown', 'Indeterminate', None, 'nan'):
        assert u.brats_id(missing) is None
    with pytest.raises(ValueError):
        u.brats_id('yes')


def rows():
    r = lambda i, b='', cohort='', grade='4': {'ID': i, 'BraTS21 ID': b, 'BraTS21 Segmentation Cohort': cohort,
                                               'WHO CNS Grade': grade, 'IDH': 'wildtype'}
    return [r('UCSF-PDGM-004', 'BraTS2021_00097', 'Training'),       # in our training cases
            r('UCSF-PDGM-005', grade='2'),                           # not linked: test
            r('UCSF-PDGM-007', 'unknown'),                           # 'unknown' is no id: test
            r('UCSF-PDGM-009', 'BraTS2021_00001', 'Validation'),     # linked, not in our cases
            r('UCSF-PDGM-0429', 'BraTS2021_00639', 'Training'),      # two ids for one patient
            r('UCSF-PDGM-0429_FU003d', 'BraTS2021_00557', 'Training'),
            r('UCSF-PDGM-0431'),                                     # linked through its follow-up only
            r('UCSF-PDGM-0431_FU001d', 'BraTS2021_00700', 'Training'),
            r('UCSF-PDGM-0396'),                                     # not linked, with a follow-up: first scan only
            r('UCSF-PDGM-0396_FU175d')]


def test_select_test_cases(tmp_path):
    path = tmp_path / 'meta.csv'
    header = list(rows()[0])
    path.write_text('﻿' + ','.join(header) + '\n'
                    + '\n'.join(','.join(r[h] for h in header) for r in rows()) + '\n')
    read = u.read_metadata(path)
    assert read == rows()
    s = u.select_test_cases(read, ours={'BraTS2021_00097', 'BraTS2021_00639', 'BraTS2021_00557', 'BraTS2021_00700'})
    assert s['test'] == ['UCSF-PDGM-0005', 'UCSF-PDGM-0007', 'UCSF-PDGM-0396']
    c = s['counts']
    assert c['scans'] == 10 and c['patients'] == 7 and c['follow_up_scans'] == 3
    assert c['scans_with_brats_id'] == 5 and c['linked_patients'] == 4 and c['unlinked_patients'] == 3
    assert c['linked_patients_by_cohort'] == {'Training': 3, 'Validation': 1}
    assert c['patients_with_two_brats_ids'] == 1
    assert c['brats_ids_in_our_training_cases'] == 4 and c['brats_ids_not_in_our_training_cases'] == 1
    assert u.clinical(read, s['test'])['UCSF-PDGM-0005'] == {'WHO CNS Grade': '2', 'IDH': 'wildtype'}


def test_select_files():
    listing = ['UCSF-PDGM-v5/UCSF-PDGM-0005_nifti/UCSF-PDGM-0005_' + s + '.nii.gz'
               for s in ('FLAIR', 'T1', 'T1c', 'T2', 'tumor_segmentation', 'T1c_bias', 'ADC', 'brain_segmentation')]
    listing += ['UCSF-PDGM-v5/UCSF-PDGM-0007_nifti/UCSF-PDGM-0007_' + s + '.nii.gz'
                for s in ('FLAIR', 'T1', 'T2', 'tumor_segmentation')]                 # no T1c
    listing += ['UCSF-PDGM-v5/UCSF-PDGM-0008_nifti/UCSF-PDGM-0008_FLAIR.nii.gz']      # not wanted
    paths, problems = u.select_files(listing, ['UCSF-PDGM-0005', 'UCSF-PDGM-0007'])
    assert list(paths) == ['UCSF-PDGM-0005'] and problems == {'UCSF-PDGM-0007': ['no T1c file']}
    assert paths['UCSF-PDGM-0005']['T1c'].endswith('0005_T1c.nii.gz')
    assert set(paths['UCSF-PDGM-0005']) == set(u.FILES) | {u.SEG}
    _, twice = u.select_files(listing + ['other/UCSF-PDGM-0005_T2.nii.gz'], ['UCSF-PDGM-0005'])
    assert twice == {'UCSF-PDGM-0005': ['2 T2 files']}


def write_case(folder, case, affine, labels_dtype=np.float32, offset=0.0, shape=(20, 24, 16)):
    '''Files named as in the TCIA package, in a nested folder. Channel k holds (k + 1)
    times a random field; the labels are stored as BraTS values (1, 2, 4).'''
    d = folder / 'pkg' / f'{case}_nifti'
    d.mkdir(parents=True)
    rng = np.random.default_rng(0)
    field = np.zeros(shape, np.float32)
    field[2:-2, 2:-2, 2:-2] = rng.integers(1, 100, size=tuple(s - 4 for s in shape))
    for k, s in enumerate(u.FILES):
        nib.save(nib.Nifti1Image(field * (k + 1), affine), d / f'{case}_{s}.nii.gz')
    nib.save(nib.Nifti1Image(field, affine), d / f'{case}_T1c_bias.nii.gz')     # not used
    y = np.zeros(shape, labels_dtype)
    y[6:12, 8:14, 5:10] = 2           # ED
    y[7:10, 9:12, 6:8] = 1            # NCR
    y[8, 10, 6] = 4                   # ET
    if offset:
        y[y > 0] += offset
    nib.save(nib.Nifti1Image(y, affine), d / f'{case}_{u.SEG}.nii.gz')
    return field, y


def test_organize_and_read(tmp_path):
    affine = np.diag([-1.0, -1.0, 1.0, 1.0])
    affine[:3, 3] = [10, 20, -5]
    field, y = write_case(tmp_path, 'UCSF-PDGM-0005', affine, offset=1e-5)     # float labels, rounded
    raw = tmp_path / 'raw'
    assert u.organize(tmp_path / 'pkg', raw, ['UCSF-PDGM-0005', 'UCSF-PDGM-0007']) == ['UCSF-PDGM-0005']
    assert sorted(p.name for p in (raw / 'UCSF-PDGM-0005').iterdir()) == sorted(
        f'UCSF-PDGM-0005_{s}.nii.gz' for s in u.FILES + (u.SEG,))
    assert u.raw_label_values(raw, 'UCSF-PDGM-0005')[0] == 0.0
    x, labels, a = u.read_case(raw, 'UCSF-PDGM-0005')
    assert u.axcodes(a) == ('L', 'P', 'S') and x.shape == (20, 24, 16, 4) and labels.dtype == np.uint8
    for k in range(4):
        assert np.array_equal(x[..., k], field * (k + 1))
    assert labels[8, 10, 6] == 3 and labels[7, 9, 7] == 2 and labels[6, 8, 5] == 1   # ET, NCR, ED
    # reoriented to RAS: the first two axes are flipped, every voxel keeps its world position
    xr, lr, ar = u.read_case(raw, 'UCSF-PDGM-0005', target=('R', 'A', 'S'))
    assert u.axcodes(ar) == ('R', 'A', 'S')
    assert np.array_equal(xr, x[::-1, ::-1]) and np.array_equal(lr, labels[::-1, ::-1])
    ijk = np.array([8, 10, 6, 1.0])
    ijk_r = np.array([20 - 1 - 8, 24 - 1 - 10, 6, 1.0])
    assert np.allclose(a @ ijk, ar @ ijk_r) and lr[tuple(ijk_r[:3].astype(int))] == 3
    # and with the axes in another order
    xp, _, ap = u.read_case(raw, 'UCSF-PDGM-0005', target=('S', 'P', 'L'))
    assert xp.shape == (16, 24, 20, 4) and u.axcodes(ap) == ('S', 'P', 'L')


def test_bad_labels(tmp_path):
    write_case(tmp_path, 'UCSF-PDGM-0005', np.eye(4), offset=0.3)
    raw = tmp_path / 'raw'
    u.organize(tmp_path / 'pkg', raw, ['UCSF-PDGM-0005'])
    with pytest.raises(ValueError, match='whole number'):
        u.read_case(raw, 'UCSF-PDGM-0005')


def test_cache_cases_goes_on_after_a_failure(tmp_path):
    write_case(tmp_path, 'UCSF-PDGM-0005', np.eye(4), labels_dtype=np.uint8)
    write_case(tmp_path / 'b', 'UCSF-PDGM-0007', np.eye(4), labels_dtype=np.float32, offset=0.3)
    raw = tmp_path / 'raw'
    u.organize(tmp_path / 'pkg', raw, ['UCSF-PDGM-0005'])
    u.organize(tmp_path / 'b' / 'pkg', raw, ['UCSF-PDGM-0007'])
    cases = ['UCSF-PDGM-0005', 'UCSF-PDGM-0007', 'UCSF-PDGM-0009']
    cached, failures = u.cache_cases(raw, tmp_path / 'cache', cases, target=('R', 'A', 'S'))
    assert cached == ['UCSF-PDGM-0005'] and set(failures) == {'UCSF-PDGM-0007', 'UCSF-PDGM-0009'}
    c = msd.load_case(tmp_path / 'cache' / 'UCSF-PDGM-0005.npz')
    assert u.axcodes(c['affine']) == ('R', 'A', 'S')
    assert c['label_counts'][1:].tolist() == [6 * 6 * 5 - 3 * 3 * 2, 3 * 3 * 2 - 1, 1]
    orient = json.loads((tmp_path / 'cache' / 'orientation.json').read_text())
    assert orient['UCSF-PDGM-0005'] == {'axcodes': ['R', 'A', 'S'], 'voxel_mm': [1.0, 1.0, 1.0],
                                        'shape': [20, 24, 16]}
    assert list(json.loads((tmp_path / 'cache' / 'subjects.json').read_text())) == ['UCSF-PDGM-0005']


def test_aspera_commands():
    link = 'https://faspex.cancerimagingarchive.net/aspera/faspex/public/package?context=abc'
    cmd = u.receive_command(link, ['a/UCSF-PDGM-0005_T1.nii.gz'], '/tmp/x')
    assert cmd[:4] == ['ascli', 'faspex5', 'packages', 'receive'] and cmd[-1] == 'a/UCSF-PDGM-0005_T1.nii.gz'
    with pytest.raises(ValueError):
        u.receive_command(link, ['--to-folder=/'], '/tmp/x')
    assert u.browse_command(link)[-1] == f'--url={link}'
    text = 'some log line\n' + json.dumps([{'path': 'p/a.nii.gz', 'type': 'file'},
                                           {'path': 'p', 'type': 'directory'}, {'name': 'b.nii.gz'}])
    assert u.parse_listing(text) == ['p/a.nii.gz', 'b.nii.gz']


def test_cache_cases_in_parts(tmp_path):
    for n in (5, 7):
        write_case(tmp_path / str(n), f'UCSF-PDGM-000{n}', np.eye(4), labels_dtype=np.uint8)
        u.organize(tmp_path / str(n) / 'pkg', tmp_path / 'raw', [f'UCSF-PDGM-000{n}'])
    u.cache_cases(tmp_path / 'raw', tmp_path / 'cache', ['UCSF-PDGM-0005'])
    u.cache_cases(tmp_path / 'raw', tmp_path / 'cache', ['UCSF-PDGM-0007'])
    assert list(json.loads((tmp_path / 'cache' / 'subjects.json').read_text())) == ['UCSF-PDGM-0005', 'UCSF-PDGM-0007']
    assert set(json.loads((tmp_path / 'cache' / 'orientation.json').read_text())) == {'UCSF-PDGM-0005', 'UCSF-PDGM-0007'}


def test_cache_cases_keeps_labels_outside_the_brain(tmp_path):
    _, y = write_case(tmp_path, 'UCSF-PDGM-0005', np.eye(4), labels_dtype=np.uint8)
    d = tmp_path / 'pkg' / 'UCSF-PDGM-0005_nifti'
    y[0:2, 8:10, 5:7] = 2         # edema where all images are 0, beyond the brain box
    nib.save(nib.Nifti1Image(y, np.eye(4)), d / f'UCSF-PDGM-0005_{u.SEG}.nii.gz')
    u.organize(tmp_path / 'pkg', tmp_path / 'raw', ['UCSF-PDGM-0005'])
    with pytest.raises(ValueError):
        msd.preprocess(tmp_path / 'raw', 'UCSF-PDGM-0005', u.read_case)
    cached, failures = u.cache_cases(tmp_path / 'raw', tmp_path / 'cache', ['UCSF-PDGM-0005'])
    assert cached == ['UCSF-PDGM-0005'] and not failures
    c = msd.load_case(tmp_path / 'cache' / 'UCSF-PDGM-0005.npz')
    assert c['box'].tolist() == [[0, 18], [2, 22], [2, 14]]
    assert (c['labels'] > 0).sum() == (y > 0).sum()
    assert int(c['labelled_outside_brain']) == 2 * 2 * 2
