'''Validation scores each epoch, and a time estimate.

DeepVoid's ``callbacks.Validation`` logs void and halo scores, which have no
meaning here. ``MRIValidation`` scores the same fixed validation crops every
epoch and logs per-label and per-region Dice. Like DeepVoid's, it uses the
averaged weights when given DeepVoid's ``EMA``, and its numbers go into the
epoch logs that DeepVoid's ``RunState`` writes to ``log.csv`` and uses for
early stopping. With a log folder it also writes one validation slice per
epoch to TensorBoard, as DeepVoid's does. Requires TensorFlow / Keras 3.
'''

from __future__ import annotations

import contextlib
import time
from pathlib import Path

import keras
import numpy as np
import tensorflow as tf

from deepvoid.evaluate import confusion_matrix

from .metrics import CLASS_NAMES, mean_region_dice
from .msd import REGIONS

# Label colors for the TensorBoard slice: background, edema, non-enhancing, enhancing.
PALETTE = np.array([[0, 0, 0], [0, 200, 0], [220, 0, 0], [255, 220, 0]], np.uint8)


class MRIValidation(keras.callbacks.Callback):
    '''Scores fixed validation crops at the end of every epoch.

    ``batches`` is a list of (x, y) pairs, e.g. from
    ``sampler.fixed_batches``. Adds to the epoch logs:

    - ``val_loss``: unweighted cross-entropy;
    - ``val_dice_<label>`` for edema, non_enhancing and enhancing (label Dice);
    - ``val_dice_WT``, ``val_dice_TC``, ``val_dice_ET`` (region Dice);
    - ``val_mean_region_dice``: the mean of the three region Dice scores, the
      default early-stopping monitor.

    All counts are pooled over all validation crops before the Dice is taken,
    so a crop without enhancing tumor never gives a Dice of 0/0.
    '''

    def __init__(self, batches: list, ema=None, predictor=None, log_dir: str | Path | None = None):
        super().__init__()
        self.batches, self.ema, self.predictor = batches, ema, predictor
        self.writer = None
        if log_dir is not None:
            self.writer = tf.summary.create_file_writer(str(Path(log_dir) / 'validation'))
            self.slice = slice_with_most_tumor(batches)

    def on_epoch_end(self, epoch, logs=None):
        cm, nll, count = 0, 0.0, 0
        tp, fp, fn = ({r: 0 for r in REGIONS} for _ in range(3))
        with self.ema.swapped() if self.ema else contextlib.nullcontext():
            for i, (x, y) in enumerate(self.batches):
                p = np.asarray((self.predictor or self.model).predict_on_batch(x), np.float32)
                pred = p.argmax(-1)
                if self.writer is not None and i == self.slice[0]:
                    shown = pred[self.slice[1], :, :, self.slice[2]]
                cm = cm + confusion_matrix(y, pred, n_classes=len(CLASS_NAMES))
                nll += -np.log(np.clip(np.take_along_axis(p, y[..., None].astype(int), -1),
                                       1e-7, 1)).sum()
                count += y.size
                for r, ids in REGIONS.items():
                    a, b = np.isin(pred, ids), np.isin(y, ids)
                    tp[r] += int((a & b).sum())
                    fp[r] += int((a & ~b).sum())
                    fn[r] += int((~a & b).sum())
        d = np.diag(cm).astype(float)
        label_dice = np.where(cm.sum(0) + cm.sum(1) > 0, 2 * d / np.maximum(cm.sum(0) + cm.sum(1), 1), 0)
        regions = mean_region_dice(tp, fp, fn)
        if logs is not None:
            logs['val_loss'] = nll / count
            logs.update({f'val_dice_{n}': float(label_dice[i]) for i, n in enumerate(CLASS_NAMES)
                         if i > 0})
            logs.update({f'val_dice_{r}': float(regions[r]) for r in REGIONS})
            logs['val_mean_region_dice'] = regions['mean']
        if self.writer is not None:
            b, c, k = self.slice
            x, y = self.batches[b]
            flair = np.asarray(x)[c, :, :, k, 0]
            lo, hi = np.percentile(flair, [1, 99])
            gray = (np.clip((flair - lo) / max(hi - lo, 1e-6), 0, 1) * 255).astype(np.uint8)
            image = np.concatenate([np.repeat(gray[..., None], 3, -1),
                                    PALETTE[np.asarray(y)[c, :, :, k]], PALETTE[shown]], axis=1)
            with self.writer.as_default():
                tf.summary.image('validation slice: FLAIR, truth, prediction', image[None], step=epoch)
            self.writer.flush()


def slice_with_most_tumor(batches: list) -> tuple[int, int, int]:
    '''(batch, crop, z) of the axial slice with the most tumor voxels in the validation crops.'''
    best, where = -1, (0, 0, 0)
    for b, (_, y) in enumerate(batches):
        counts = (np.asarray(y) > 0).sum(axis=(1, 2))        # per crop and z
        c, k = np.unravel_index(int(counts.argmax()), counts.shape)
        if counts[c, k] > best:
            best, where = int(counts[c, k]), (b, int(c), int(k))
    return where


def backfill_tensorboard(rows: list[dict], log_dir: str | Path) -> None:
    '''Write the epochs in ``log.csv`` rows as TensorBoard scalars, named as Keras names them.

    For a run that is resumed without TensorBoard logs, so its curves start at
    the first epoch rather than at the restart.
    '''
    log_dir = Path(log_dir)
    writers = {'train': tf.summary.create_file_writer(str(log_dir / 'train')),
               'validation': tf.summary.create_file_writer(str(log_dir / 'validation'))}
    for row in rows:
        epoch = int(row['epoch'])
        for key, value in row.items():
            if key == 'epoch':
                continue
            part, name = ('validation', key[4:]) if key.startswith('val_') else ('train', key)
            with writers[part].as_default():
                tf.summary.scalar(f'epoch_{name}', float(value), step=epoch)
    for w in writers.values():
        w.flush()


class ETA(keras.callbacks.Callback):
    '''Prints the time per epoch and an estimate of the time left after each epoch,
    and adds the epoch's time in seconds to the logs as ``epoch_seconds``.'''

    def __init__(self, epochs: int):
        super().__init__()
        self.epochs = epochs

    def on_train_begin(self, logs=None):
        self.start, self.first = time.time(), None

    def on_epoch_begin(self, epoch, logs=None):
        self.epoch_start = time.time()

    def on_epoch_end(self, epoch, logs=None):
        if self.first is None:
            self.first = epoch
        if logs is not None:     # seconds for this epoch, validation included; RunState logs it
            logs['epoch_seconds'] = time.time() - self.epoch_start
        done = epoch - self.first + 1
        elapsed = time.time() - self.start
        left = elapsed / done * (self.epochs - epoch - 1)
        print(f'epoch {epoch + 1} of {self.epochs}: {elapsed / done / 60:.1f} min per epoch, '
              f'{elapsed / 60:.1f} min so far, at most about {left / 60:.0f} min left '
              f'(less if early stopping ends the run)', flush=True)
