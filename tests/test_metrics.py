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
    assert s['tumor_vs_background_mcc'] == 1.0


def test_pooled_region_dice():
    d = metrics.mean_region_dice({'WT': 5, 'TC': 0, 'ET': 1}, {'WT': 5, 'TC': 0, 'ET': 0},
                                 {'WT': 0, 'TC': 0, 'ET': 1})
    assert np.isclose(d['WT'], 10 / 15) and d['TC'] == 0.0 and np.isclose(d['ET'], 2 / 3)


def test_hd95_versions_on_shifted_cube():
    a = cube((30, 30, 30), (5, 5, 5), (15, 15, 15)).astype(bool)
    b = cube((30, 30, 30), (8, 5, 5), (18, 15, 15)).astype(bool)
    # every surface point of one cube is within 3 mm of the other's surface
    assert np.isclose(metrics.hd95_legacy(b, a), 3.0)
    assert metrics.hd95_pooled(a, b) <= metrics.hd95(a, b)
    assert metrics.hd95_legacy(a, a) == 0.0


def test_hd95_legacy_is_surface_distance():
    from surface_distance import compute_robust_hausdorff, compute_surface_distances
    from scipy import ndimage
    rng = np.random.default_rng(0)
    t = ndimage.gaussian_filter(rng.normal(size=(40, 40, 40)), 3) > 0.02
    p = ndimage.gaussian_filter(rng.normal(size=(40, 40, 40)), 3) > 0.02
    want = compute_robust_hausdorff(compute_surface_distances(t, p, (1.0, 2.0, 1.0)), 95)
    assert metrics.hd95_legacy(p, t, (1.0, 2.0, 1.0)) == want


def test_legacy_empty_rules():
    truth = cube((20, 20, 20), (5, 5, 5), (15, 15, 15), 1)       # no ET
    pred = truth.copy()
    pred[2:4, 2:4, 2:4] = 3                                      # false-positive ET
    s = metrics.region_scores(pred, truth)['ET']
    assert s['hd95_legacy'] == metrics.LEGACY_MAX_HD95 and s['sensitivity'] == 0.0
    assert np.isnan(s['hd95_pooled'])
    s = metrics.region_scores(truth, truth)['ET']               # empty in both
    assert s['hd95_legacy'] == 0.0 and s['sensitivity'] == 1.0
    s = metrics.region_scores(np.zeros_like(truth), truth)['WT']   # missed entirely
    assert s['hd95_legacy'] == metrics.LEGACY_MAX_HD95 and s['dice'] == 0.0
    assert np.isnan(metrics.region_scores(np.zeros_like(truth), truth, empty='none')['WT']['hd95_legacy'])


def test_specificity_counts_the_whole_image():
    truth = cube((20, 20, 20), (5, 5, 5), (15, 15, 15), 1)
    pred = cube((20, 20, 20), (5, 5, 5), (15, 15, 16), 1)        # 100 false-positive voxels
    s = metrics.region_scores(pred, truth)['WT']
    assert np.isclose(s['specificity'], (8000 - 1100) / (8000 - 1000))
    s = metrics.region_scores(pred, truth, image_voxels=100000)['WT']
    assert np.isclose(s['specificity'], (100000 - 1100) / (100000 - 1000))
    assert np.isclose(s['sensitivity'], 1.0)


def test_lesion_wise_by_hand():
    truth = np.zeros((40, 40, 40), np.uint8)
    truth[5:10, 5:10, 5:10] = 3          # lesion 1, 125 voxels, found exactly
    truth[25:30, 25:30, 25:30] = 3       # lesion 2, 125 voxels, missed
    truth[5:7, 30:32, 30:32] = 3         # 8 voxels: below 50, left out
    pred = np.zeros_like(truth)
    pred[5:10, 5:10, 5:10] = 3
    pred[30:33, 2:5, 2:5] = 3            # false positive, far from every lesion
    s = metrics.lesion_wise_scores(pred, truth)['ET']
    assert (s['lesions'], s['detected'], s['missed'], s['false_positives']) == (2, 1, 1, 1)
    assert np.isclose(s['dice'], (1 + 0 + 0) / 3)
    assert np.isclose(s['hd95'], (0 + 374 + 374) / 3)


def test_lesion_wise_merges_nearby_fragments_and_empty_case():
    truth = np.zeros((30, 30, 30), np.uint8)
    truth[5:10, 5:10, 5:10] = 3
    truth[12:17, 5:10, 5:10] = 3         # 2 voxels apart: merged with the first by dilation
    s = metrics.lesion_wise_scores(truth, truth)['ET']
    assert s['lesions'] == 1 and s['dice'] == 1.0 and s['hd95'] == 0.0
    empty = np.zeros_like(truth)
    s = metrics.lesion_wise_scores(empty, empty)['ET']
    assert s['dice'] == 1.0 and s['hd95'] == 0.0 and s['lesions'] == 0
