import json

import nibabel as nib
import numpy as np
import pytest

from mri_segment import brats21, msd


def write_case(folder, case, shape=(20, 24, 16), stored=(1, 2, 4), seed=0):
    '''A synthetic case on disk in the layout its id implies. Channel k is filled with k + 1
    (times a random field), so the channel order can be checked.'''
    spec = brats21.layout(case)
    rng = np.random.default_rng(seed)
    d = folder / case
    d.mkdir(parents=True)
    field = np.zeros(shape, np.int16)
    field[2:-2, 2:-2, 2:-2] = rng.integers(1, 100, size=tuple(s - 4 for s in shape))
    for k, suffix in enumerate(spec['files']):
        nib.save(nib.Nifti1Image(field * (k + 1), np.eye(4)), d / f'{case}{suffix}.nii.gz')
    y = np.zeros(shape, np.uint8)
    c = np.array(shape) // 2
    y[c[0] - 4:c[0] + 4, c[1] - 4:c[1] + 4, c[2] - 4:c[2] + 4] = stored[1]      # ED
    y[c[0] - 2:c[0] + 2, c[1] - 2:c[1] + 2, c[2] - 2:c[2] + 2] = stored[0]      # NCR
    y[c[0], c[1], c[2]] = stored[2]                                             # ET
    nib.save(nib.Nifti1Image(y, np.eye(4)), d / f'{case}{spec["seg"]}.nii.gz')
    return field


@pytest.mark.parametrize('case,stored', [('BraTS2021_00001', (1, 2, 4)), ('BraTS-GLI-00001-000', (1, 2, 3))])
def test_read_case(tmp_path, case, stored):
    field = write_case(tmp_path, case, stored=stored)
    x, y, affine = brats21.read_case(tmp_path, case)
    assert x.shape == (20, 24, 16, 4) and x.dtype == np.float32 and y.dtype == np.uint8
    for k in range(4):                      # FLAIR, T1w, T1gd, T2w in that order
        assert np.array_equal(x[..., k], field * (k + 1))
    c = (10, 12, 8)
    assert y[c] == 3                        # ET -> 3
    assert y[c[0] - 1, c[1] - 1, c[2] - 1] == 2       # NCR -> 2
    assert y[c[0] - 3, c[1] - 3, c[2] - 3] == 1       # ED -> 1
    assert brats21.raw_label_values(tmp_path, case) == [0, *sorted(stored)]
    # the regions are the same as the challenge's: WT = all, TC = NCR + ET, ET
    raw = np.asarray(nib.load(tmp_path / case / f'{case}{brats21.layout(case)["seg"]}.nii.gz').dataobj)
    masks = msd.region_masks(y)
    assert np.array_equal(masks['WT'], raw > 0)
    assert np.array_equal(masks['TC'], np.isin(raw, [stored[0], stored[2]]))
    assert np.array_equal(masks['ET'], raw == stored[2])


def test_unexpected_labels(tmp_path):
    write_case(tmp_path, 'BraTS2021_00002', stored=(1, 2, 3))      # 3 is not a BraTS 2021 label
    with pytest.raises(ValueError, match='unexpected label values'):
        brats21.read_case(tmp_path, 'BraTS2021_00002')


def test_shape_mismatch(tmp_path):
    write_case(tmp_path, 'BraTS2021_00003')
    nib.save(nib.Nifti1Image(np.zeros((20, 24, 15), np.int16), np.eye(4)),
             tmp_path / 'BraTS2021_00003' / 'BraTS2021_00003_t2.nii.gz')
    with pytest.raises(ValueError, match='shape'):
        brats21.read_case(tmp_path, 'BraTS2021_00003')


def test_find_cases_and_cache(tmp_path):
    root = tmp_path / 'extracted' / 'TrainingData'
    for i in range(3):
        write_case(root, f'BraTS2021_{i:05d}', seed=i)
    task, cases = brats21.find_cases(tmp_path / 'extracted')
    assert task == root and cases == ['BraTS2021_00000', 'BraTS2021_00001', 'BraTS2021_00002']
    msd.cache_all(task, tmp_path / 'cache', cases, read=brats21.read_case)
    summary = json.loads((tmp_path / 'cache' / 'subjects.json').read_text())
    assert sorted(summary) == cases
    c = msd.load_case(tmp_path / 'cache' / 'BraTS2021_00000.npz')
    assert c['image'].dtype == np.int16 and c['image'].shape == (16, 20, 12, 4)   # cropped to the brain
    assert summary['BraTS2021_00000']['label_counts'][1:] == [8 ** 3 - 4 ** 3, 4 ** 3 - 1, 1]


def test_msd_reader_default(tmp_path):
    '''preprocess without ``read`` still reads the Decathlon layout.'''
    task = tmp_path / 'Task01_BrainTumour'
    (task / 'imagesTr').mkdir(parents=True)
    (task / 'labelsTr').mkdir()
    x = np.zeros((20, 20, 20, 4), np.float32)
    x[3:-3, 3:-3, 3:-3] = np.arange(1, 5)
    y = np.zeros((20, 20, 20), np.uint8)
    y[8:12, 8:12, 8:12] = 3
    nib.save(nib.Nifti1Image(x, np.eye(4)), task / 'imagesTr' / 'BRATS_001.nii.gz')
    nib.save(nib.Nifti1Image(y, np.eye(4)), task / 'labelsTr' / 'BRATS_001.nii.gz')
    a = msd.preprocess(task, 'BRATS_001')
    b = msd.preprocess(task, 'BRATS_001', read=msd.read_case)
    assert a.keys() == b.keys()
    for k in a:
        assert np.array_equal(a[k], b[k])
    assert a['image'].shape == (14, 14, 14, 4) and a['label_counts'][3] == 64


def test_block_means():
    a = np.arange(6 * 4 * 2, dtype=float).reshape(6, 4, 2)
    m = brats21.block_means(a, 2)
    assert m.shape == (2, 2, 2)
    assert np.isclose(m[0, 0, 0], a[:3, :2, :1].mean()) and np.isclose(m[1, 1, 1], a[3:, 2:, 1:].mean())
    with pytest.raises(ValueError):
        brats21.block_means(a, 3)


def test_fingerprints_find_rescaled_copy(tmp_path):
    from conftest import fake_case
    cache = tmp_path / 'cache'
    cache.mkdir()
    cases = {f'C{i}': fake_case((36, 40, 32), i) for i in range(4)}
    cases['C4'] = dict(cases['C1'], image=(cases['C1']['image'] * 3).astype(np.int16))   # rescaled copy
    for name, c in cases.items():
        msd.save_case(c, cache / f'{name}.npz')
    names = sorted(cases)
    prints = brats21.fingerprints(cache, names, n=8)
    assert prints.shape == (5, 512) and np.allclose(np.linalg.norm(prints, axis=1), 1, atol=1e-5)
    pairs, best = brats21.similar_pairs(prints, names, 0.99)
    assert [(a, b) for a, b, _ in pairs] == [('C1', 'C4')]
    assert best[names.index('C1')] > 0.999
    again = brats21.fingerprints(cache, names, n=8)       # read back from fingerprints_8.npz
    assert np.array_equal(prints, again)


def test_pair_report(tmp_path):
    from conftest import fake_case
    a = fake_case((20, 20, 20), 0)
    b = dict(a, image=(a['image'] * 2).astype(np.int16))
    labels = a['labels'].copy()
    labels[labels == 2] = 1
    c = dict(a, labels=labels)
    for name, case in (('A', a), ('B', b), ('C', c)):
        msd.save_case(case, tmp_path / f'{name}.npz')
    r = msd.pair_report(tmp_path, 'A', 'B')
    assert r['same_shape'] and np.allclose(r['channel_corr'], 1) and r['tumor_dice'] == 1
    r = msd.pair_report(tmp_path, 'A', 'C')
    assert r['tumor_dice'] == 1 and r['label_agreement'] < 1
    msd.save_case(fake_case((22, 20, 20), 1), tmp_path / 'D.npz')
    assert msd.pair_report(tmp_path, 'A', 'D')['channel_corr'] is None


def test_save_folds(tmp_path):
    cases = [f'BraTS2021_{i:05d}' for i in range(23)]
    folds = brats21.save_folds(tmp_path / 'folds.json', cases)
    assert len(folds) == 5 and sorted(sum((f['val'] for f in folds), [])) == cases
    assert folds == msd.nnunet_folds(cases)
    assert brats21.save_folds(tmp_path / 'folds.json', cases) == folds
    with pytest.raises(ValueError):
        brats21.save_folds(tmp_path / 'folds.json', cases[:-1])


def test_save_folds_sorted_by_2021_ids(tmp_path):
    # 2023 ids whose 2021 ids sort in another order, like the -001 scans
    cases = [f'BraTS-GLI-{i:05d}-000' for i in range(20)] + [f'BraTS-GLI-{i:05d}-001' for i in range(3)]
    old = {c: f'BraTS2021_{i:05d}' for i, c in enumerate(cases[:20])}
    old.update({c: f'BraTS2021_{1500 + i:05d}' for i, c in enumerate(cases[20:])})
    old[cases[0]], old[cases[21]] = old[cases[21]], old[cases[0]]
    header = ['BraTS2023', 'BraTS2021', 'BraTS2020']
    rows = [[c, old[c], 'N/A'] for c in reversed(cases)] + [[None, None, None]]
    sort_by = brats21.ids_2021(header, rows, cases)
    assert sort_by == old
    path = tmp_path / 'folds.json'
    plain = brats21.save_folds(path, cases)
    folds = brats21.save_folds(path, cases, sort_by)     # replaces the file sorted by case id
    assert (tmp_path / 'folds_sorted_by_case_id.json').exists()
    assert json.loads(path.read_text())['sorted_by'] == 'BraTS2021 id'
    expected = msd.nnunet_folds(list(old.values()))
    back = {v: k for k, v in old.items()}
    assert [sorted(back[k] for k in f['val']) for f in expected] == [f['val'] for f in folds]
    assert folds != plain
    assert brats21.save_folds(path, cases, sort_by) == folds
    with pytest.raises(ValueError):
        brats21.save_folds(path, cases[:-1], {c: old[c] for c in cases[:-1]})
    with pytest.raises(ValueError):
        brats21.ids_2021(header, rows[1:], cases)
    assert brats21.patient('BraTS-GLI-00097-001') == '00097'


def test_save_fold_split(tmp_path):
    cases = [f'BraTS-GLI-{i:05d}-000' for i in range(60)] + [f'BraTS-GLI-{i:05d}-001' for i in range(0, 60, 3)]
    brats21.save_folds(tmp_path / 'folds.json', cases)
    folds = json.loads((tmp_path / 'folds.json').read_text())['folds']
    s = brats21.save_fold_split(tmp_path / 'split1.json', tmp_path / 'folds.json', 1)
    assert s['test'] == folds[1]['val']
    assert sorted(s['train'] + s['val']) == sorted(folds[1]['train']) and not set(s['train']) & set(s['val'])
    assert len(s['val']) >= np.ceil(0.05 * len(folds[1]['train']))
    assert not {brats21.patient(c) for c in s['val']} & {brats21.patient(c) for c in s['train']}
    assert brats21.save_fold_split(tmp_path / 'split1.json', tmp_path / 'folds.json', 1) == s
    with pytest.raises(ValueError):
        brats21.save_fold_split(tmp_path / 'split1.json', tmp_path / 'folds.json', 1, seed=5)
    assert train_read(tmp_path / 'split1.json') == s


def train_read(path):
    return json.loads(path.read_text())['subjects']


def test_layout():
    assert brats21.layout('BraTS2021_00000')['name'] == 'BraTS 2021'
    assert brats21.layout('BraTS-GLI-00000-000')['name'] == 'BraTS 2023'
    with pytest.raises(ValueError):
        brats21.layout('BRATS_001')


def test_download_skips_existing(tmp_path, monkeypatch):
    '''With a fake Synapse client: a file of the right size is not downloaded again.'''
    import sys
    import types
    calls = []

    class Entity:
        name = 'data.zip'
        _file_handle = {'contentSize': 5}

        def __init__(self, path=None):
            self.path = path

    class Synapse:
        def __init__(self, silent=False):
            pass

        def login(self, authToken):
            calls.append(('login', authToken))

        def get(self, entity, downloadFile=True, downloadLocation=None, ifcollision=None):
            calls.append(('get', downloadFile))
            if downloadFile:
                p = tmp_path / 'data.zip'
                p.write_bytes(b'12345')
                return Entity(str(p))
            return Entity()

    monkeypatch.setitem(sys.modules, 'synapseclient', types.SimpleNamespace(Synapse=Synapse))
    path = brats21.download('syn1', tmp_path, 'token')
    assert path.read_bytes() == b'12345' and ('get', True) in calls
    calls.clear()
    assert brats21.download('syn1', tmp_path, 'token') == path
    assert ('get', True) not in calls


def test_figures(tmp_path, monkeypatch):
    import matplotlib
    matplotlib.use('Agg')
    from mri_segment import figures
    from conftest import fake_case
    cache = tmp_path / 'cache'
    cache.mkdir()
    for i in range(3):
        msd.save_case(fake_case((30, 32, 28), i), cache / f'C{i}.npz')
    msd.save_case(dict(fake_case((30, 32, 28), 0), image=(fake_case((30, 32, 28), 0)['image'] * 2).astype(np.int16)),
                  cache / 'C3.npz')
    summary = {}
    for c in ['C0', 'C1', 'C2', 'C3']:
        d = msd.load_case(cache / f'{c}.npz')
        summary[c] = {'cropped_shape': list(d['labels'].shape), 'labelled_outside_brain': 0,
                      'label_counts': np.bincount(d['labels'].ravel(), minlength=4).tolist()}
    case = figures.example_case(sorted(summary), {c: summary[c]['label_counts'] for c in summary})
    figures.show_subject(cache, case, brats21.LABELS, path=tmp_path / 'subject.png')
    figures.label_counts(summary, brats21.LABELS, path=tmp_path / 'counts.png')
    figures.intensities(cache, ['C0', 'C1'], path=tmp_path / 'intensities.png')
    figures.brain_sizes(summary, path=tmp_path / 'sizes.png')
    names = sorted(summary)
    pairs, best = brats21.similar_pairs(brats21.fingerprints(cache, names, n=8), names, 0.99)
    figures.fingerprint_pairs(cache, pairs, best, 0.99, path=tmp_path / 'pairs.png')
    assert all((tmp_path / f).exists() for f in ('subject.png', 'counts.png', 'intensities.png', 'sizes.png', 'pairs.png'))


def test_download_token(tmp_path, monkeypatch):
    '''The token is trimmed, and a refused or missing token raises SynapseLoginError.'''
    import sys
    import types
    seen = []

    class Synapse:
        def __init__(self, silent=False):
            pass

        def login(self, authToken):
            seen.append(authToken)
            raise RuntimeError('401 Client Error: Invalid access token')

    monkeypatch.setitem(sys.modules, 'synapseclient', types.SimpleNamespace(Synapse=Synapse))
    with pytest.raises(brats21.SynapseLoginError, match='Personal Access Token'):
        brats21.download('syn1', tmp_path, '  abc123\n')
    assert seen == ['abc123']
    with pytest.raises(brats21.SynapseLoginError, match='No Synapse token'):
        brats21.download('syn1', tmp_path, ' \n')
