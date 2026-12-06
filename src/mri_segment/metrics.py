'''Scores for one subject: per label, per BraTS region, HD95 and lesion-wise.

- Per label (edema, non-enhancing, enhancing): DeepVoid's
  ``evaluate.confusion_matrix`` and ``evaluate.scores`` with the MRI class
  names. The F1 of a label is its Dice. These are the numbers the Medical
  Segmentation Decathlon and nnU-Net's Task01 table report.
- Per region (WT, TC, ET; see ``msd.REGIONS``): each region is a binary
  mask, so DeepVoid's ``evaluate.binary_scores`` gives its precision,
  recall, Dice (= F1), IoU and MCC.
- HD95 per region, in mm, in three versions. All take the surface of each
  mask and the distance from every surface point of one mask to the nearest
  surface point of the other, in both directions; they differ in what the
  surface is and how the two directions are combined.

  - ``hd95_legacy``: the version used by the BraTS legacy metric code (the
    whole-volume HD95 of BraTS 2021 to 2023,
    github.com/rachitsaluja/BraTS-2023-Metrics), computed with DeepMind's
    ``surface-distance`` package (github.com/google-deepmind/surface-distance).
    The surface is made of the faces between voxels, each weighted by its
    area; the 95th percentile is taken in each direction and the larger of
    the two is reported. This is the HD95 to compare with published BraTS
    results.
  - ``hd95``: this package's own version. The surface is the set of mask
    voxels with a 6-neighbor outside the mask, all weighted equally; the
    95th percentile is taken in each direction and the larger is reported.
    It is close to ``hd95_legacy`` but not the same.
  - ``hd95_pooled``: the version in the current official BraTS evaluation
    package (github.com/BraTS/BraTS_evaluation, through panoptica): surface
    voxels as in ``hd95``, but the distances of both directions are pooled
    and one 95th percentile is taken. It is never larger than ``hd95``.

- Sensitivity and specificity per region, as in the BraTS legacy metric
  code: TP / (TP + FN) and TN / (TN + FP). Subjects are stored cropped to
  the brain's bounding box, so ``image_voxels`` (the voxel count of the
  original image) is used to count the true negatives over the whole image,
  as the BraTS code does; outside the box both masks are empty.

- Lesion-wise Dice and HD95 (``lesion_wise_scores``). An auxiliary metric,
  reported next to the whole-volume Dice and ``hd95_legacy``, which stay the
  primary scores. See that function for the method.

Empty regions. When a region is empty in both the reference and the
prediction, Dice is 0/0, and when it is empty in either, HD95 has no surface
to measure from. With ``empty='brats'`` (the default) these get the values
of the BraTS evaluation:

- empty in both: Dice 1, every HD95 0, sensitivity 1;
- ``hd95``, as described by Isensee et al. 2020 (arXiv:2011.00848, Sec.
  2.1): 373.13 mm, the length of the diagonal of the 240 x 240 x 155 mm
  image, when the region is empty in the reference only (false positives).
  No source I found gives a value for a region in the reference but missing
  from the prediction, so that stays NaN;
- ``hd95_legacy``: 374 mm when either mask is empty and the other is not,
  the value the BraTS legacy metric code puts in place of an infinite HD95;
- ``hd95_pooled``: NaN when either mask is empty. It is reported for
  comparison only, and the current BraTS package's empty-mask rules are not
  reproduced here.

With ``empty='none'``, every undefined value is NaN. MCC, IoU, precision,
recall and specificity are NaN wherever their denominator is 0.
``reference_empty`` and ``prediction_empty`` are recorded so the cases can be
counted. (DeepVoid's ``binary_scores`` on its own gives 0 for every undefined
value.) The per-label Dice follows the same rule for a label absent from both
the reference and the prediction.
'''

from __future__ import annotations

import numpy as np
from scipy import ndimage
from surface_distance import compute_robust_hausdorff, compute_surface_distances

from deepvoid.evaluate import binary_scores, confusion_matrix, scores

from .msd import LABELS, REGIONS

CLASS_NAMES = ('background', 'edema', 'non_enhancing', 'enhancing')
BRATS_MAX_HD95 = 373.13       # mm; HD95 BraTS assigns to false positives in an empty region
LEGACY_MAX_HD95 = 374.0       # mm; the BraTS legacy metric code's value for an infinite HD95
IMAGE_VOXELS = 240 * 240 * 155   # voxels in a BraTS / MSD Task01 image
EMPTY = ('brats', 'none')


def label_scores(pred: np.ndarray, truth: np.ndarray, mask: np.ndarray | None = None,
                 empty: str = 'brats') -> dict:
    '''Per-label precision, recall, F1 (Dice), accuracy and 4-class MCC.

    DeepVoid's ``scores`` also reports class 0 against the rest under the
    names ``void_mcc`` and ``void_iou``. With class 0 as background, that is
    the whole tumor, so they are renamed ``tumor_vs_background_mcc`` and
    ``tumor_vs_background_iou`` here.
    '''
    cm = confusion_matrix(truth, pred, n_classes=len(LABELS), mask=mask)
    s = scores(cm, class_names=CLASS_NAMES)
    s['tumor_vs_background_mcc'] = s.pop('void_mcc')
    s['tumor_vs_background_iou'] = s.pop('void_iou')
    for i, name in enumerate(CLASS_NAMES[1:], start=1):
        if cm[i, :].sum() == 0 and cm[:, i].sum() == 0:      # absent from both: 0 / 0
            s[f'{name}_f1'] = 1.0 if _check(empty) == 'brats' else float('nan')
    return {**s, 'confusion_matrix': cm.tolist()}


def surface(mask: np.ndarray) -> np.ndarray:
    '''Voxels of ``mask`` with at least one of their 6 neighbors outside it.'''
    return mask & ~ndimage.binary_erosion(mask, structure=ndimage.generate_binary_structure(3, 1),
                                          border_value=0)


def _directed_distances(a: np.ndarray, b: np.ndarray, spacing) -> tuple[np.ndarray, np.ndarray]:
    '''Distances (mm) from each surface voxel of ``a`` to the surface of ``b``, and back.'''
    sa, sb = surface(a), surface(b)
    to_b = ndimage.distance_transform_edt(~sb, sampling=spacing)[sa]
    to_a = ndimage.distance_transform_edt(~sa, sampling=spacing)[sb]
    return to_b, to_a


def hd95(a: np.ndarray, b: np.ndarray, spacing=(1.0, 1.0, 1.0)) -> float:
    '''Symmetric 95th-percentile Hausdorff distance between two masks, in mm.

    The larger of the two directed 95th percentiles over surface voxels.
    NaN if either mask is empty.
    '''
    if not a.any() or not b.any():
        return float('nan')
    to_b, to_a = _directed_distances(a, b, spacing)
    return float(max(np.percentile(to_b, 95), np.percentile(to_a, 95)))


def hd95_pooled(a: np.ndarray, b: np.ndarray, spacing=(1.0, 1.0, 1.0)) -> float:
    '''95th percentile of the surface distances of both directions pooled, in mm.

    The definition of the current BraTS evaluation package (panoptica).
    NaN if either mask is empty.
    '''
    if not a.any() or not b.any():
        return float('nan')
    return float(np.percentile(np.concatenate(_directed_distances(a, b, spacing)), 95))


def hd95_legacy(pred: np.ndarray, truth: np.ndarray, spacing=(1.0, 1.0, 1.0)) -> float:
    '''HD95 of the BraTS legacy metric code, in mm, with DeepMind's ``surface-distance``.

    0 if both masks are empty, ``inf`` if only one is (``region_scores``
    turns that into 374 mm with ``empty='brats'``).
    '''
    truth, pred = np.asarray(truth, bool), np.asarray(pred, bool)
    if not truth.any() and not pred.any():
        return 0.0
    if not truth.any() or not pred.any():
        return float('inf')
    d = compute_surface_distances(truth, pred, tuple(float(v) for v in spacing))
    return float(compute_robust_hausdorff(d, 95))


def region_scores(pred: np.ndarray, truth: np.ndarray, spacing=(1.0, 1.0, 1.0),
                  with_hd95: bool = True, empty: str = 'brats',
                  image_voxels: int | None = None) -> dict:
    '''Scores of each BraTS region (WT, TC, ET) for one subject.

    ``empty`` sets the values for empty regions (see the module docstring).
    ``image_voxels`` is the voxel count of the original image when ``pred``
    and ``truth`` are cropped from it; the voxels outside the crop are
    counted as true negatives for the specificity. None uses ``pred.size``.
    '''
    brats = _check(empty) == 'brats'
    outside = 0 if image_voxels is None else int(image_voxels) - pred.size
    if outside < 0:
        raise ValueError(f'image_voxels {image_voxels} is smaller than the array ({pred.size})')
    out = {}
    for name, ids in REGIONS.items():
        p, t = np.isin(pred, ids), np.isin(truth, ids)
        tp = int((p & t).sum())
        fp = int((p & ~t).sum())
        fn = int((~p & t).sum())
        tn = int(p.size - tp - fp - fn)
        s = {k: float(v) for k, v in binary_scores(tp, fp, fn, tn).items()}
        empty_ref, empty_pred = not t.any(), not p.any()
        s['dice'] = s.pop('f1')
        s['sensitivity'] = tp / (tp + fn) if tp + fn else float('nan')
        s['specificity'] = (tn + outside) / (tn + outside + fp) if tn + outside + fp else float('nan')
        if empty_ref and empty_pred:            # 0 / 0
            s['dice'] = 1.0 if brats else float('nan')
            s['iou'] = float('nan')
            if brats:
                s['sensitivity'] = 1.0
        elif empty_ref and brats:               # false positives only
            s['sensitivity'] = 0.0
        if empty_ref or empty_pred:
            s['mcc'] = float('nan')
        if empty_pred:
            s['precision'] = float('nan')
        if empty_ref:
            s['recall'] = float('nan')
        if with_hd95:
            s['hd95'] = s['hd95_pooled'] = float('nan')
            if not empty_ref and not empty_pred:
                to_t, to_p = _directed_distances(p, t, spacing)
                s['hd95'] = float(max(np.percentile(to_t, 95), np.percentile(to_p, 95)))
                s['hd95_pooled'] = float(np.percentile(np.concatenate([to_t, to_p]), 95))
            s['hd95_legacy'] = hd95_legacy(p, t, spacing)
            if brats and empty_ref:
                s['hd95'] = 0.0 if empty_pred else BRATS_MAX_HD95
            if brats and empty_ref and empty_pred:
                s['hd95_pooled'] = 0.0
            if np.isinf(s['hd95_legacy']):
                s['hd95_legacy'] = LEGACY_MAX_HD95 if brats else float('nan')
            if not brats and empty_ref and empty_pred:
                s['hd95_legacy'] = float('nan')
        s.update(reference_empty=empty_ref, prediction_empty=empty_pred,
                 reference_voxels=int(t.sum()), predicted_voxels=int(p.sum()))
        out[name] = s
    return out


def lesion_wise_scores(pred: np.ndarray, truth: np.ndarray, spacing=(1.0, 1.0, 1.0),
                       dilation: int = 3, min_volume: float = 50.0) -> dict:
    '''Lesion-wise Dice and HD95 per region, the BraTS 2023 method. An auxiliary metric.

    Reimplemented from the description and settings of the BraTS 2023
    lesion-wise metric code (github.com/rachitsaluja/BraTS-2023-Metrics),
    with the adult glioma settings as defaults. The whole-volume Dice and
    ``hd95_legacy`` from :func:`region_scores` stay the primary scores; this
    one says how well separate lesions are found.

    For each region:

    1. Reference lesions. The reference mask is split into connected
       components (26-connectivity). Components that fall in the same
       component of the reference dilated ``dilation`` times (18-connected
       structuring element) are merged into one lesion, so nearby fragments
       count as one lesion.
    2. Predicted components: connected components (26-connectivity) of the
       prediction.
    3. Each reference lesion is matched with every predicted component that
       overlaps the lesion dilated ``dilation`` times. The lesion's Dice and
       HD95 (``hd95_legacy``) are computed against the union of those
       components; a lesion with no match (false negative) gets Dice 0 and
       HD95 374 mm.
    4. Predicted components matched with no lesion are false positives.
    5. Lesions with a volume of at most ``min_volume`` mm^3 are left out.
       The score is the sum over the remaining lesions divided by their
       number plus the number of false positives, which count as Dice 0 and
       HD95 374 mm. With no lesions and no false positives, Dice is 1 and
       HD95 0.

    Returns for each region ``dice``, ``hd95``, and the counts ``lesions``
    (above ``min_volume``), ``detected`` (of those, matched), ``missed``
    and ``false_positives``.
    '''
    spacing = tuple(float(v) for v in spacing)
    voxel_volume = float(np.prod(spacing))
    conn26 = np.ones((3, 3, 3), bool)
    grow = ndimage.generate_binary_structure(3, 2)
    out = {}
    for name, ids in REGIONS.items():
        p, t = np.isin(pred, ids), np.isin(truth, ids)
        pred_cc, _ = ndimage.label(p, structure=conn26)
        grown_cc, n_grown = ndimage.label(ndimage.binary_dilation(t, grow, iterations=dilation),
                                          structure=conn26)
        lesions = np.where(t, grown_cc, 0)          # reference voxels labelled by merged lesion
        matched, dice, hd = set(), [], []
        detected = missed = 0
        for k in range(1, n_grown + 1):
            lesion = lesions == k
            if not lesion.any():
                continue
            near = ndimage.binary_dilation(lesion, grow, iterations=dilation)
            hits = np.unique(pred_cc[near & (pred_cc > 0)])
            matched.update(int(h) for h in hits)
            if lesion.sum() * voxel_volume <= min_volume:
                continue
            found = np.isin(pred_cc, hits) if len(hits) else np.zeros_like(lesion)
            inter = int((found & lesion).sum())
            dice.append(2 * inter / (int(found.sum()) + int(lesion.sum())))
            h = hd95_legacy(found, lesion, spacing)
            hd.append(LEGACY_MAX_HD95 if np.isinf(h) else h)
            detected += bool(len(hits))
            missed += not len(hits)
        n_fp = len(set(np.unique(pred_cc[pred_cc > 0]).tolist()) - matched)
        n = len(dice) + n_fp
        out[name] = {'dice': float(sum(dice) / n) if n else 1.0,
                     'hd95': float((sum(hd) + LEGACY_MAX_HD95 * n_fp) / n) if n else 0.0,
                     'lesions': len(dice), 'detected': detected, 'missed': missed,
                     'false_positives': n_fp}
    return out


def _check(empty: str) -> str:
    if empty not in EMPTY:
        raise ValueError(f'empty must be one of {EMPTY}, not {empty!r}')
    return empty


def mean_region_dice(tp: dict, fp: dict, fn: dict) -> dict:
    '''Dice per region from voxel counts pooled over many crops, and their mean.

    Used during validation, where crops are pooled so no region is empty.
    '''
    d = {r: 2 * tp[r] / (2 * tp[r] + fp[r] + fn[r]) if (2 * tp[r] + fp[r] + fn[r]) else 0.0
         for r in REGIONS}
    d['mean'] = float(np.mean([d[r] for r in REGIONS]))
    return d
