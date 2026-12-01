'''Random training crops from many subjects, built on the CPU.

DeepVoid's ``CropSampler`` keeps every volume on the GPU and cuts cubes of
one size from a single periodic box. Here there are hundreds of subjects of
different sizes (about 9.5 GB for the training subjects in int16), so the
crops are read from memory-mapped ``.npy`` files written by
:func:`mri_segment.msd.to_local`, and only the crops are held in memory.

What is kept from DeepVoid's sampler:

- stateless randomness: batch ``i`` of epoch ``e`` always holds the same
  crops for a given seed, so a resumed run sees the data it would have seen
  without the interruption, and ``set_epoch`` (called by DeepVoid's
  ``RunState``) moves to the next epoch's crops;
- the symmetries are applied with DeepVoid's ``pipeline._symmetry``.

What is new:

- each crop comes from a randomly chosen subject and, with probability
  ``tumour_fraction`` (1/3 by default), is placed so it contains a voxel of
  one of the tumour labels present in that subject, the label chosen at
  random. nnU-Net uses the same share and the same choice of label
  (arXiv:1904.08128, p. 17), but fixes the number of such crops per batch,
  rounded and at least 1: that is 1 of 2 crops at batch 2 and 3 of 8 at
  batch 8. Drawing each crop separately gives every batch size the same
  expected share, so runs with different batch sizes see tumour equally
  often;
- crops can be any shape (each side a multiple of 16 for a depth-5 U-Net),
  and are zero-padded where they reach past the brain's bounding box;
- each subject and channel is standardized with its own mean and standard
  deviation over the brain voxels where that channel is non-zero (saved by
  ``to_local``); voxels outside the brain, voxels a channel's scan did not
  cover, and the padding are 0 (see :func:`standardize`);
- spatial augmentation: ``'none'``, ``'lr'`` (a left-right flip with
  probability 1/2), ``'flips'`` (each axis flipped independently with
  probability 1/2, nnU-Net's mirroring, pp. 17 and 33) or ``'cube'`` (one of
  the 48 symmetries of a cube, as in DeepVoid; needs a cubic crop, and gives
  orientations no scanner produces). Drawn separately for each crop;
- optional intensity augmentation with nnU-Net's ranges (p. 32), applied
  per crop and channel on that channel's non-zero voxels: brightness (multiply by
  U(0.7, 1.3), probability 0.15) and contrast (stretch about the brain mean
  by U(0.65, 1.5), probability 0.15, then clip to the crop's original range).
  The paper only says contrast multiplies the intensities and clips them to
  the original range; stretching about the mean is my reading of
  "contrast".

Requires TensorFlow / Keras 3 (for ``keras.utils.PyDataset`` and the symmetries).
'''

from __future__ import annotations

import json
from pathlib import Path

import keras
import numpy as np
import tensorflow as tf

from deepvoid.pipeline import _symmetry

SPATIAL = ('none', 'lr', 'flips', 'cube')


class Subject:
    '''One subject's arrays on local disk, opened as memory maps.'''

    def __init__(self, folder: Path, case: str, stats: dict):
        self.case = case
        self.image = np.load(folder / f'{case}_image.npy', mmap_mode='r')    # (x, y, z, 4)
        self.labels = np.load(folder / f'{case}_labels.npy', mmap_mode='r')  # (x, y, z)
        with np.load(folder / f'{case}_tumour.npz') as f:
            self.tumour = {int(k[5:]): f[k] for k in f.files}     # label -> (n, 3) voxel indices
        self.mean = np.asarray(stats['mean'], np.float32)
        self.std = np.asarray(stats['std'], np.float32)
        self.shape = np.array(self.labels.shape)


def load_subjects(folder: str | Path, cases: list[str]) -> list[Subject]:
    folder = Path(folder)
    stats = json.loads((folder / 'stats.json').read_text())
    return [Subject(folder, c, stats[c]) for c in cases]


def standardize(image: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    '''(x - mean) / std per channel where the channel is non-zero, 0 elsewhere.

    Zero is the value outside the brain, and also where a channel's scan did
    not cover part of the brain (in some subjects FLAIR is 0 over the back of
    the brain while the other channels are not). Both become 0 after
    standardization, the channel's brain mean, instead of a large negative
    value. ``mean`` and ``std`` come from the same voxels (``msd.channel_stats``).
    '''
    x = image.astype(np.float32)
    return np.where(x != 0, (x - mean) / std, 0.0).astype(np.float32)


def check_crop(crop, divisor: int = 16) -> tuple[int, int, int]:
    crop = tuple(int(c) for c in (crop if np.ndim(crop) else (crop,) * 3))
    if len(crop) != 3 or any(c % divisor for c in crop):
        raise ValueError(f'crop {crop}: each of the 3 sides must be a multiple of {divisor}')
    return crop


class CropSampler(keras.utils.PyDataset):
    '''Batches of random crops for ``model.fit``.

    Parameters
    ----------
    subjects:
        From :func:`load_subjects`.
    crop:
        Crop shape (x, y, z), or one side for a cube.
    batch_size, steps_per_epoch:
        Crops per batch, batches per epoch.
    tumour_fraction:
        Probability that a crop is placed so it contains tumour.
    spatial:
        ``'none'``, ``'lr'``, ``'flips'`` or ``'cube'``; see the module docstring.
    intensity:
        Brightness and contrast augmentation on or off.
    seed:
        With the epoch and batch index, fixes every batch.
    label_copies:
        For a model with deep supervision, the labels are returned this many
        times, one per output.
    divisor:
        Each crop side must be a multiple of this (2^(depth - 1)).
    '''

    def __init__(self, subjects: list[Subject], crop=96, batch_size: int = 8,
                 steps_per_epoch: int = 200, tumour_fraction: float = 1 / 3,
                 spatial: str = 'flips', intensity: bool = False, seed: int = 0,
                 label_copies: int = 1, divisor: int = 16, **kwargs):
        super().__init__(**kwargs)
        if spatial not in SPATIAL:
            raise ValueError(f'spatial must be one of {SPATIAL}, not {spatial!r}')
        self.crop = np.array(check_crop(crop, divisor))
        if spatial == 'cube' and len(set(self.crop.tolist())) > 1:
            raise ValueError("spatial='cube' permutes axes, so it needs a cubic crop")
        self.subjects, self.batch_size, self.steps = subjects, batch_size, steps_per_epoch
        self.tumour_fraction = float(tumour_fraction)
        self.spatial, self.intensity, self.seed = spatial, intensity, seed
        self.label_copies = label_copies
        self.set_epoch(0)

    def __len__(self) -> int:
        return self.steps

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __getitem__(self, index):
        return self.batch(np.random.default_rng([self.seed, self.epoch, index]))

    def batch(self, rng: np.random.Generator):
        b = self.batch_size
        x = np.zeros((b, *self.crop, 4), np.float32)
        y = np.zeros((b, *self.crop), np.uint8)
        for i in range(b):
            s = self.subjects[rng.integers(len(self.subjects))]
            origin = self._origin(s, rng, tumour=rng.random() < self.tumour_fraction)
            x[i], y[i] = self._cut(s, origin)
            if self.intensity:
                x[i] = _intensity(x[i], y[i], rng)
            x[i], y[i] = self._spatial(x[i], y[i], rng)
        y = y.astype(np.int32)
        return x, (y,) * self.label_copies if self.label_copies > 1 else y

    def _origin(self, s: Subject, rng, tumour: bool) -> np.ndarray:
        '''Crop corner on the subject's grid; may be negative or reach past the end.

        Along an axis where the brain is smaller than the crop, the crop
        covers it entirely; otherwise the crop lies inside the brain box.
        A tumour crop also contains a random voxel of a random tumour label
        present in the subject.
        '''
        lo = np.minimum(0, s.shape - self.crop)
        hi = np.maximum(0, s.shape - self.crop)
        if tumour and s.tumour:
            label = list(s.tumour)[rng.integers(len(s.tumour))]
            v = s.tumour[label][rng.integers(len(s.tumour[label]))]
            lo, hi = np.maximum(lo, v - self.crop + 1), np.minimum(hi, v)
        return lo + (rng.random(3) * (hi - lo + 1)).astype(int)

    def _cut(self, s: Subject, origin: np.ndarray):
        '''The crop at ``origin``, standardized, zero-padded outside the subject's box.'''
        a = np.maximum(origin, 0)
        e = np.minimum(origin + self.crop, s.shape)
        src = tuple(slice(i, j) for i, j in zip(a, e))
        dst = tuple(slice(i, j) for i, j in zip(a - origin, e - origin))
        x = np.zeros((*self.crop, 4), np.float32)
        y = np.zeros(tuple(self.crop), np.uint8)
        x[dst] = standardize(np.asarray(s.image[src]), s.mean, s.std)
        y[dst] = s.labels[src]
        return x, y

    def _spatial(self, x, y, rng):
        if self.spatial == 'none':
            return x, y
        if self.spatial == 'lr':
            flips = [rng.integers(2), 0, 0]
        else:
            flips = rng.integers(2, size=3).tolist()
        p = int(rng.integers(6)) if self.spatial == 'cube' else 0
        p, flips = tf.constant(p, tf.int32), tf.constant(flips, tf.int32)
        x = _symmetry(tf.constant(x[None]), p, flips)[0].numpy()
        y = _symmetry(tf.constant(y[None]), p, flips)[0].numpy()
        return x, y


def _intensity(x: np.ndarray, y: np.ndarray, rng) -> np.ndarray:
    '''Brightness and contrast per channel, on its non-zero voxels only (see the module docstring).'''
    x = x.copy()
    for c in range(x.shape[-1]):
        brain = x[..., c] != 0
        if not brain.any():
            continue
        v = x[..., c][brain]
        lo, hi = v.min(), v.max()
        if rng.random() < 0.15:
            v = v * rng.uniform(0.7, 1.3)
        if rng.random() < 0.15:
            m = v.mean()
            v = np.clip((v - m) * rng.uniform(0.65, 1.5) + m, lo, hi)
        x[..., c][brain] = v
    return x


def fixed_batches(sampler: CropSampler, n_batches: int) -> list[tuple[np.ndarray, np.ndarray]]:
    '''The first ``n_batches`` batches of epoch 0, kept in memory (for validation).'''
    sampler.set_epoch(0)
    out = []
    for i in range(n_batches):
        x, y = sampler[i]
        out.append((x, y[0] if isinstance(y, tuple) else y))
    return out
