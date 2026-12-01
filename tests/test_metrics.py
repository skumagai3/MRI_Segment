import numpy as np

from mri_segment import metrics


def cube(shape, lo, hi, value=1):
    a = np.zeros(shape, np.uint8)
    a[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] = value
    return a


def test_region_dice_by_hand():
    truth = cube((20, 20, 20), (5, 5, 5), (15, 15, 15), 1)       # edema only
    pred = cube((20, 20, 20), (5, 5, 5), (15, 15, 10), 1)        # half of it
    s = metrics.region_scores(pred, truth)
    assert np.isclose(s['WT']['dice'], 2 * 500 / (500 + 1000))
    assert s['TC']['reference_empty'] and s['TC']['prediction_empty']
    assert s['TC']['dice'] == 1.0 and s['TC']['hd95'] == 0.0           # BraTS convention
    s = metrics.region_scores(pred, truth, empty='none')
    assert np.isnan(s['TC']['dice']) and np.isnan(s['TC']['hd95'])


def test_false_positive_in_empty_region():
    truth = cube((20, 20, 20), (5, 5, 5), (10, 10, 10), 1)
    pred = truth.copy()
    pred[6, 6, 6] = 3                                                   # one false ET voxel
    s = metrics.region_scores(pred, truth)['ET']
    assert s['dice'] == 0.0 and s['hd95'] == metrics.BRATS_MAX_HD95
    assert np.isnan(metrics.region_scores(pred, truth, empty='none')['ET']['hd95'])


def test_missed_region():
    truth = cube((20, 20, 20), (5, 5, 5), (10, 10, 10), 3)
    pred = np.zeros_like(truth)
    s = metrics.region_scores(pred, truth)['ET']
    assert s['dice'] == 0.0 and np.isnan(s['hd95']) and np.isnan(s['mcc'])     # no rule found


def test_label_absent_from_both():
    truth = cube((10, 10, 10), (2, 2, 2), (6, 6, 6), 1)
    assert metrics.label_scores(truth, truth)['enhancing_f1'] == 1.0
    assert np.isnan(metrics.label_scores(truth, truth, empty='none')['enhancing_f1'])


def test_unknown_convention():
    import pytest
    with pytest.raises(ValueError):
        metrics.region_scores(np.zeros((4, 4, 4)), np.zeros((4, 4, 4)), empty='zero')


def test_hd95_of_shifted_cube():
    a = cube((40, 40, 40), (10, 10, 10), (20, 20, 20)).astype(bool)
    b = np.roll(a, 3, axis=0)
    assert np.isclose(metrics.hd95(a, b), 3.0)
    assert metrics.hd95(a, a) == 0.0
    assert np.isclose(metrics.hd95(a, b, spacing=(2.0, 1.0, 1.0)), 6.0)


def test_label_scores_names():
    truth = cube((10, 10, 10), (2, 2, 2), (6, 6, 6), 2)
    s = metrics.label_scores(truth, truth)
    assert s['non_enhancing_f1'] == 1.0 and 'void_mcc' not in s
    assert s['tumour_vs_background_mcc'] == 1.0


def test_pooled_region_dice():
    d = metrics.mean_region_dice({'WT': 5, 'TC': 0, 'ET': 1}, {'WT': 5, 'TC': 0, 'ET': 0},
                                 {'WT': 0, 'TC': 0, 'ET': 1})
    assert np.isclose(d['WT'], 10 / 15) and d['TC'] == 0.0 and np.isclose(d['ET'], 2 / 3)
