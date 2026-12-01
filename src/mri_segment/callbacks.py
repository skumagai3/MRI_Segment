'''Validation scores each epoch, and a time estimate.

DeepVoid's ``callbacks.Validation`` logs void and halo scores, which have no
meaning here. ``MRIValidation`` scores the same fixed validation crops every
epoch and logs per-label and per-region Dice. Like DeepVoid's, it uses the
averaged weights when given DeepVoid's ``EMA``, and its numbers go into the
epoch logs that DeepVoid's ``RunState`` writes to ``log.csv`` and uses for
early stopping. Requires TensorFlow / Keras 3.
'''

from __future__ import annotations

import contextlib
import time

import keras
import numpy as np

from deepvoid.evaluate import confusion_matrix

from .metrics import CLASS_NAMES, mean_region_dice
from .msd import REGIONS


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
    so a crop without enhancing tumour does not need a convention.
    '''

    def __init__(self, batches: list, ema=None, predictor=None):
        super().__init__()
        self.batches, self.ema, self.predictor = batches, ema, predictor

    def on_epoch_end(self, epoch, logs=None):
        cm, nll, count = 0, 0.0, 0
        tp, fp, fn = ({r: 0 for r in REGIONS} for _ in range(3))
        with self.ema.swapped() if self.ema else contextlib.nullcontext():
            for x, y in self.batches:
                p = np.asarray((self.predictor or self.model).predict_on_batch(x), np.float32)
                pred = p.argmax(-1)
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


class ETA(keras.callbacks.Callback):
    '''Prints the time per epoch and an estimate of the time left after each epoch.'''

    def __init__(self, epochs: int):
        super().__init__()
        self.epochs = epochs

    def on_train_begin(self, logs=None):
        self.start, self.first = time.time(), None

    def on_epoch_end(self, epoch, logs=None):
        if self.first is None:
            self.first = epoch
        done = epoch - self.first + 1
        elapsed = time.time() - self.start
        left = elapsed / done * (self.epochs - epoch - 1)
        print(f'epoch {epoch + 1} of {self.epochs}: {elapsed / done / 60:.1f} min per epoch, '
              f'{elapsed / 60:.1f} min so far, at most about {left / 60:.0f} min left '
              f'(less if early stopping ends the run)', flush=True)
