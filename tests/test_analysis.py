import math

import matplotlib
import nibabel as nib
import numpy as np
import pytest

from mri_segment import analysis, msd

matplotlib.use('Agg')


def region(ref, pred, dice):
    return {'dice': dice, 'hd95_legacy': 374.0 if (ref == 0) != (pred == 0) else 2.0,
            'reference_voxels': ref, 'predicted_voxels': pred}


def subject(wt, tc, et, cm=None):
    cm = np.diag([1000, 50, 20, 10]) if cm is None else cm
    return {'labels': {'confusion_matrix': np.asarray(cm).tolist()},
            'regions': {'WT': region(*wt), 'TC': region(*tc), 'ET': region(*et)}}


def fake_scores():
    folds = [{'train': ['BraTS-GLI-00002-000', 'BraTS-GLI-00001-001'], 'val': ['BraTS-GLI-00001-000', 'BraTS-GLI-00003-000']},
             {'train': ['BraTS-GLI-00001-000', 'BraTS-GLI-00003-000'], 'val': ['BraTS-GLI-00002-000', 'BraTS-GLI-00001-001']}]
    scores = {
        0: {'subjects': {
            'BraTS-GLI-00001-000': subject((100, 90, 0.9), (40, 0, 0.0), (10, 0, 0.0)),        # TC, ET missed
            'BraTS-GLI-00003-000': subject((100, 100, 0.95), (40, 40, 0.9), (0, 5, 0.0))}},    # ET false positive
        1: {'subjects': {
            'BraTS-GLI-00002-000': subject((100, 20, 0.3), (40, 30, 0.7), (10, 8, 0.8)),       # low WT Dice
            'BraTS-GLI-00001-001': subject((100, 95, 0.97), (40, 41, 0.95), (0, 0, 1.0),
                                           cm=[[1000, 0, 0, 0], [0, 50, 0, 0], [0, 10, 30, 0], [0, 0, 0, 0]])}}}
    nnunet = {0: {c: {r: {'dice': 0.5} for r in analysis.REGIONS} for c in scores[0]['subjects']}}
    return folds, scores, nnunet


def test_case_table():
    folds, scores, nnunet = fake_scores()
    rows = analysis.case_table(scores, folds, nnunet)
    assert [r['case'] for r in rows] == ['BraTS-GLI-00001-000', 'BraTS-GLI-00003-000',
                                         'BraTS-GLI-00001-001', 'BraTS-GLI-00002-000']
    by = {r['case']: r for r in rows}
    assert by['BraTS-GLI-00001-000']['two_scans'] and by['BraTS-GLI-00001-000']['other_scan_in_training']
    assert by['BraTS-GLI-00001-001']['two_scans'] and by['BraTS-GLI-00001-001']['other_scan_in_training']
    assert not by['BraTS-GLI-00003-000']['two_scans'] and not by['BraTS-GLI-00003-000']['other_scan_in_training']
    assert by['BraTS-GLI-00001-000']['hd95_TC'] == 374.0 and by['BraTS-GLI-00001-000']['reference_TC'] == 40
    assert by['BraTS-GLI-00003-000']['nnunet_dice_ET'] == 0.5
    assert math.isnan(by['BraTS-GLI-00002-000']['nnunet_dice_WT'])


def test_save_table(tmp_path):
    folds, scores, nnunet = fake_scores()
    rows = analysis.case_table(scores, folds, nnunet)
    analysis.save_table(rows, tmp_path / 't.csv')
    lines = (tmp_path / 't.csv').read_text().splitlines()
    assert len(lines) == 5 and lines[0].startswith('fold,case,patient')


def test_failure_categories():
    folds, scores, nnunet = fake_scores()
    f = analysis.failure_categories(analysis.case_table(scores, folds, nnunet))
    assert f == {'BraTS-GLI-00001-000': ['region missed'],
                 'BraTS-GLI-00003-000': ['false positive in an empty region'],
                 'BraTS-GLI-00002-000': ['low WT Dice']}
    assert 'BraTS-GLI-00002-000' not in analysis.failure_categories(
        analysis.case_table(scores, folds, nnunet), wt_dice=0.2)


def test_label_confusion():
    _, scores, _ = fake_scores()
    total, frac = analysis.label_confusion(scores, cases=['BraTS-GLI-00001-001'])
    assert total[2].tolist() == [0, 10, 30, 0]
    assert np.allclose(frac[2], [0, 0.25, 0.75, 0]) and np.isnan(frac[3]).all()
    total, _ = analysis.label_confusion(scores)
    assert total[0, 0] == 4000


def test_plots_run(tmp_path):
    folds, scores, nnunet = fake_scores()
    rows = analysis.case_table(scores, folds, nnunet)
    f = analysis.failure_categories(rows)
    analysis.plot_fold_spread(rows, tmp_path / 'a.png')
    analysis.plot_dice_vs_volume(rows, f, tmp_path / 'b.png')
    analysis.plot_paired_nnunet(rows, f, tmp_path / 'c.png')
    analysis.plot_et_empty(rows, tmp_path / 'd.png')
    for name in 'abcd':
        assert (tmp_path / f'{name}.png').stat().st_size > 0


def test_plot_cases(tmp_path):
    from conftest import fake_case
    cache = tmp_path / 'cache'
    cache.mkdir()
    c = fake_case((20, 24, 18), 0)
    c['shape'] = np.array([30, 32, 26])
    c['box'] = np.array([[4, 24], [3, 27], [5, 23]])
    msd.save_case(c, cache / 'BraTS-GLI-00001-000.npz')
    pred = c['labels'].copy()
    pred[pred == 3] = 1
    np.savez_compressed(tmp_path / 'ours.npz', labels=pred)
    full = np.zeros((30, 32, 26), np.uint8)
    full[4:24, 3:27, 5:23] = c['labels']
    nib.save(nib.Nifti1Image(full, np.eye(4)), tmp_path / 'nn.nii.gz')
    row = {'fold': 0, 'case': 'BraTS-GLI-00001-000'}
    for r in analysis.REGIONS:
        row.update({f'dice_{r}': 0.5, f'nnunet_dice_{r}': 1.0, f'reference_{r}': 10})
    analysis.plot_cases(['BraTS-GLI-00001-000', 'BraTS-GLI-00001-000'], cache,
                        {'BraTS-GLI-00001-000': tmp_path / 'ours.npz'},
                        {'BraTS-GLI-00001-000': tmp_path / 'nn.nii.gz'},
                        {'BraTS-GLI-00001-000': row}, focus={'BraTS-GLI-00001-000': 'ET'},
                        path=tmp_path / 'e.png')
    assert (tmp_path / 'e.png').stat().st_size > 0
    analysis.plot_cases(['BraTS-GLI-00001-000'], cache, {'BraTS-GLI-00001-000': tmp_path / 'ours.npz'},
                        {'BraTS-GLI-00001-000': None}, {'BraTS-GLI-00001-000': row}, compact=True,
                        path=tmp_path / 'f.png')
    assert (tmp_path / 'f.png').stat().st_size > 0
    analysis.plot_cases(['BraTS-GLI-00001-000'], cache, {'BraTS-GLI-00001-000': tmp_path / 'ours.npz'},
                        None, {'BraTS-GLI-00001-000': row}, label_names=msd.LABELS,
                        path=tmp_path / 'g.png')         # no nnU-Net column, Decathlon label names
    assert (tmp_path / 'g.png').stat().st_size > 0
    assert analysis._focus_slice([np.zeros((3, 3, 5), bool)]) == 2


def test_ranked_cases():
    rows = []
    for i, d in enumerate([0.9, 0.5, 0.7, 0.95, 0.6]):
        row = {'fold': 0, 'case': f'C{i}'}
        for r in analysis.REGIONS:
            row.update({f'dice_{r}': d, f'reference_{r}': 10})
        rows.append(row)
    rows[3]['reference_ET'] = 0                                   # not ranked: no ET in the reference
    rows.append({**rows[0], 'fold': 1, 'case': 'other fold'})
    assert analysis.ranked_cases(rows, 0) == [('C0', 1, 4), ('C2', 2, 4)]
    assert analysis.ranked_cases(rows, 0, [4]) == [('C1', 4, 4)]
    with pytest.raises(ValueError):
        analysis.ranked_cases(rows, 0, [5])


def test_case_table_with_other_grouping():
    folds = [{'train': ['A', 'B'], 'val': ['C', 'D']}]
    scores = {0: {'subjects': {'C': subject((100, 90, 0.9), (40, 40, 0.9), (10, 10, 0.9)),
                               'D': subject((100, 90, 0.9), (40, 40, 0.9), (10, 10, 0.9))}}}
    group = {'A': 0, 'B': 1, 'C': 0, 'D': 2}.get       # C shares a group with A in training
    rows = analysis.case_table(scores, folds, patient=group)
    assert [(r['case'], r['other_scan_in_training']) for r in rows] == [('C', True), ('D', False)]
    assert all(math.isnan(r['nnunet_dice_WT']) for r in rows)
