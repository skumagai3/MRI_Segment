'''Scores for one subject: per label, per BraTS region, and HD95.

- Per label (edema, non-enhancing, enhancing): DeepVoid's
  ``evaluate.confusion_matrix`` and ``evaluate.scores`` with the MRI class
  names. The F1 of a label is its Dice. These are the numbers the Medical
  Segmentation Decathlon and nnU-Net's Task01 table report.
- Per region (WT, TC, ET; see ``msd.REGIONS``): each region is a binary
  mask, so DeepVoid's ``evaluate.binary_scores`` gives its precision,
  recall, Dice (= F1), IoU and MCC.
- HD95 per region: the 95th percentile of the distances from each surface
  voxel of one mask to the nearest surface voxel of the other, taken in both
  directions; the larger of the two is reported, in mm.

Empty regions. When a region is empty in both the reference and the
prediction, Dice is 0/0, and when it is empty in either, HD95 has no surface
to measure from. With ``empty='brats'`` (the default) these get the values
the BraTS evaluation assigns, as described by Isensee et al. 2020
(arXiv:2011.00848, Sec. 2.1):

- empty in both: Dice 1, HD95 0;
- empty in the reference only (false positives): Dice 0, HD95 373.13 mm.
  373.13 is the length of the diagonal of the 240 x 240 x 155 mm image.

No source I found gives HD95 for a region that is in the reference but
missing from the prediction, so that stays NaN. With ``empty='none'``, every
undefined value is NaN. MCC, IoU, precision and recall are NaN wherever their
denominator is 0 in either case. ``reference_empty`` and ``prediction_empty``
are recorded so the cases can be counted. (DeepVoid's ``binary_scores`` on its
own gives 0 for every undefined value.) The per-label Dice follows the same
rule for a label absent from both the reference and the prediction.
'''

from __future__ import annotations

import numpy as np
from scipy import ndimage

from deepvoid.evaluate import binary_scores, confusion_matrix, scores

from .msd import LABELS, REGIONS

CLASS_NAMES = ('background', 'edema', 'non_enhancing', 'enhancing')
BRATS_MAX_HD95 = 373.13       # mm; HD95 BraTS assigns to false positives in an empty region
EMPTY = ('brats', 'none')


def label_scores(pred: np.ndarray, truth: np.ndarray, mask: np.ndarray | None = None,
                 empty: str = 'brats') -> dict:
    '''Per-label precision, recall, F1 (Dice), accuracy and 4-class MCC.

    DeepVoid's ``scores`` also reports class 0 against the rest under the
    names ``void_mcc`` and ``void_iou``. With class 0 as background, that is
    the whole tumour, so they are renamed ``tumour_vs_background_mcc`` and
    ``tumour_vs_background_iou`` here.
    '''
    cm = confusion_matrix(truth, pred, n_classes=len(LABELS), mask=mask)
    s = scores(cm, class_names=CLASS_NAMES)
    s['tumour_vs_background_mcc'] = s.pop('void_mcc')
    s['tumour_vs_background_iou'] = s.pop('void_iou')
    for i, name in enumerate(CLASS_NAMES[1:], start=1):
        if cm[i, :].sum() == 0 and cm[:, i].sum() == 0:      # absent from both: 0 / 0
            s[f'{name}_f1'] = 1.0 if _check(empty) == 'brats' else float('nan')
    return {**s, 'confusion_matrix': cm.tolist()}


def surface(mask: np.ndarray) -> np.ndarray:
    '''Voxels of ``mask`` with at least one of their 6 neighbours outside it.'''
    return mask & ~ndimage.binary_erosion(mask, structure=ndimage.generate_binary_structure(3, 1),
                                          border_value=0)


def hd95(a: np.ndarray, b: np.ndarray, spacing=(1.0, 1.0, 1.0)) -> float:
    '''Symmetric 95th-percentile Hausdorff distance between two masks, in mm.

    NaN if either mask is empty.
    '''
    if not a.any() or not b.any():
        return float('nan')
    sa, sb = surface(a), surface(b)
    to_b = ndimage.distance_transform_edt(~sb, sampling=spacing)[sa]
    to_a = ndimage.distance_transform_edt(~sa, sampling=spacing)[sb]
    return float(max(np.percentile(to_b, 95), np.percentile(to_a, 95)))


def region_scores(pred: np.ndarray, truth: np.ndarray, spacing=(1.0, 1.0, 1.0),
                  with_hd95: bool = True, empty: str = 'brats') -> dict:
    '''Scores of each BraTS region (WT, TC, ET) for one subject.

    ``empty`` sets the values for empty regions (see the module docstring).
    '''
    brats = _check(empty) == 'brats'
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
        if empty_ref and empty_pred:            # 0 / 0
            s['dice'] = 1.0 if brats else float('nan')
            s['iou'] = float('nan')
        if empty_ref or empty_pred:
            s['mcc'] = float('nan')
        if empty_pred:
            s['precision'] = float('nan')
        if empty_ref:
            s['recall'] = float('nan')
        if with_hd95:
            s['hd95'] = hd95(p, t, spacing)
            if brats and empty_ref:
                s['hd95'] = 0.0 if empty_pred else BRATS_MAX_HD95
        s.update(reference_empty=empty_ref, prediction_empty=empty_pred,
                 reference_voxels=int(t.sum()), predicted_voxels=int(p.sum()))
        out[name] = s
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
