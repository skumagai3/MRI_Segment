'''Prediction for a whole subject from overlapping crops.

The scheme is DeepVoid's (``deepvoid.predict.predict_volume``): crops of
shape ``crop`` whose starts advance by ``crop - 2 * margin``, and only the
central part of each prediction, at least ``margin`` voxels from the crop's
edges, is kept. DeepVoid's version wraps around the edges of a periodic cube
and uses one side length on every axis. A brain is neither, so here each
axis is zero-padded instead (0 is the value outside the brain after
standardization), and the axes can have different lengths.

Test-time augmentation reuses DeepVoid's ``with_tta``: ``'flips'`` averages
over the 8 axis reflections (nnU-Net's mirroring, arXiv:1904.08128, p. 17);
``'full'`` adds axis permutations and needs a cubic crop.
'''

from __future__ import annotations

from typing import Callable

import numpy as np

from deepvoid.predict import with_tta

from .sampler import check_crop


def tiles(length: int, crop: int, margin: int) -> tuple[int, int, int]:
    '''Number of crops along an axis, and the padding before and after it.'''
    step = crop - 2 * margin
    if step <= 0:
        raise ValueError(f'margin {margin} leaves nothing of a crop of {crop}')
    n = -(-length // step)
    return n, margin, n * step + 2 * margin - length - margin


def predict_subject(predict_fn: Callable[[np.ndarray], np.ndarray], x: np.ndarray,
                    crop=128, margin: int = 16, batch_size: int = 2, tta: str = 'none',
                    n_classes: int = 4, divisor: int = 16) -> np.ndarray:
    '''Class scores (softmax outputs) for every voxel of one subject.

    Parameters
    ----------
    predict_fn:
        Maps (B, cx, cy, cz, channels) to (B, cx, cy, cz, n_classes), e.g.
        ``model.predict_on_batch``.
    x:
        The standardized subject, (X, Y, Z, channels).
    crop, margin:
        Crop shape (or one side) and the border dropped from each prediction.
    tta:
        ``'none'``, ``'flips'`` or ``'full'``.

    Returns float32 scores of shape (X, Y, Z, n_classes).
    '''
    crop = check_crop(crop, divisor)
    if tta == 'full' and len(set(crop)) > 1:
        raise ValueError("tta='full' permutes axes, so it needs a cubic crop")
    if tta != 'none':
        predict_fn = with_tta(predict_fn, tta)
    shape = x.shape[:3]
    plan = [tiles(n, c, margin) for n, c in zip(shape, crop)]
    xp = np.pad(x, [(lo, hi) for _, lo, hi in plan] + [(0, 0)])
    steps = [c - 2 * margin for c in crop]
    out = np.zeros((*[n * s for (n, _, _), s in zip(plan, steps)], n_classes), np.float32)
    starts = [(i, j, k) for i in range(plan[0][0]) for j in range(plan[1][0])
              for k in range(plan[2][0])]
    for b in range(0, len(starts), batch_size):
        chunk = starts[b:b + batch_size]
        batch = np.stack([xp[i * steps[0]:i * steps[0] + crop[0],
                             j * steps[1]:j * steps[1] + crop[1],
                             k * steps[2]:k * steps[2] + crop[2]] for i, j, k in chunk])
        p = np.asarray(predict_fn(batch), np.float32)
        for (i, j, k), q in zip(chunk, p):
            out[i * steps[0]:(i + 1) * steps[0], j * steps[1]:(j + 1) * steps[1],
                k * steps[2]:(k + 1) * steps[2]] = q[margin:margin + steps[0],
                                                     margin:margin + steps[1],
                                                     margin:margin + steps[2]]
    return out[:shape[0], :shape[1], :shape[2]]


def uncrop(labels: np.ndarray, box: np.ndarray, shape) -> np.ndarray:
    '''Put labels predicted on the brain's bounding box back on the original grid.'''
    full = np.zeros(tuple(int(s) for s in shape), labels.dtype)
    full[tuple(slice(int(a), int(b)) for a, b in box)] = labels
    return full


def save_nifti(labels: np.ndarray, affine: np.ndarray, path) -> None:
    '''Write a label array as NIfTI with the subject's original affine.'''
    import nibabel as nib
    nib.save(nib.Nifti1Image(labels.astype(np.uint8), affine), str(path))
