'''The data figures of notebooks 01 and 04, for any cache written by ``msd.cache_all``.

Each function draws one figure, saves it if a path is given and shows it.
The label names and channel names are passed in, since the two datasets
name label 2 differently (see :mod:`mri_segment.brats21`).
'''

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

from . import msd

# background transparent, then labels 1 (edema), 2 (non-enhancing / necrotic core), 3 (enhancing)
LABEL_COLORS = ['#00000000', '#f6c85f', '#6f4e7c', '#ca472f']


def _save_show(fig, path):
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=110, bbox_inches='tight')
    plt.show()


def example_case(cases: list[str], counts: dict) -> str:
    '''A case with all three tumor labels and a tumor of median size among those.'''
    full = [c for c in cases if (np.asarray(counts[c])[1:] > 0).all()]
    wt = np.array([np.asarray(counts[c])[1:].sum() for c in full])
    return full[int(np.argsort(wt)[len(wt) // 2])]


def show_subject(cache: str | Path, case: str, labels=msd.LABELS, channels=msd.CHANNELS,
                 path: str | Path | None = None) -> None:
    '''The four channels and the labels at the axial and coronal slices with the most tumor.'''
    c = msd.load_case(Path(cache) / f'{case}.npz')
    x, y, box = c['image'].astype(np.float32), c['labels'], c['box']
    tumor = y > 0
    z = int(np.argmax(tumor.sum((0, 1))))    # axial slice with the largest tumor area
    yy = int(np.argmax(tumor.sum((0, 2))))   # coronal slice with the largest tumor area
    views = [('axial', lambda a: a[:, :, z], f'z = {box[2][0] + z} mm', ('x: left to right (mm)', 'y: back to front (mm)'),
              (box[0], box[1])),
             ('coronal', lambda a: a[:, yy, :], f'y = {box[1][0] + yy} mm', ('x: left to right (mm)', 'z: bottom to top (mm)'),
              (box[0], box[2]))]
    fig, axes = plt.subplots(2, 5, figsize=(22, 9.5))
    for row, (name, cut, where, (xlabel, ylabel), (bx, by)) in zip(axes, views):
        extent = [bx[0], bx[1], by[0], by[1]]   # crop position on the original 1 mm grid
        brain = cut((x != 0).any(-1))
        for k, ch in enumerate(channels):
            img = cut(x[..., k])
            vmax = np.percentile(img[brain], 99.5)
            im = row[k].imshow(img.T, origin='lower', cmap='gray', vmin=0, vmax=vmax, extent=extent)
            fig.colorbar(im, ax=row[k], fraction=0.046, pad=0.02, label='intensity (arbitrary units)')
            row[k].set_title(f'{ch}, {name} slice {where}')
        img = cut(x[..., 0])
        row[4].imshow(img.T, origin='lower', cmap='gray', vmin=0, vmax=np.percentile(img[brain], 99.5),
                      extent=extent)
        row[4].imshow(cut(y).T, origin='lower', cmap=ListedColormap(LABEL_COLORS), vmin=-0.5, vmax=3.5,
                      alpha=0.6, interpolation='nearest', extent=extent)
        row[4].set_title(f'labels over {channels[0]}, {name} slice {where}')
        row[4].legend(handles=[Patch(color=LABEL_COLORS[i], label=f'{i} {labels[i]}') for i in (1, 2, 3)],
                      loc='upper left', bbox_to_anchor=(1.02, 1), borderaxespad=0, fontsize=9)
        for ax in row:
            ax.set_xlabel(xlabel)
            ax.set_ylabel(ylabel)
    fig.suptitle(f'Subject {case}: the four MRI channels and the tumor labels (1 mm voxels, cropped to the brain)')
    _save_show(fig, path)


def label_counts(summary: dict, labels=msd.LABELS, path: str | Path | None = None) -> None:
    '''Prints and plots how much of the brain each label is, and the size of the scored regions.

    ``summary`` is the ``subjects.json`` written by ``msd.cache_all``.
    '''
    cases = sorted(summary)
    C = np.array([summary[c]['label_counts'] for c in cases])    # (subjects, 4)
    brain = C.sum(1)                                              # brain voxels plus any labelled voxel outside them
    pooled = C.sum(0) / brain.sum()
    per_subject = C / brain[:, None]
    print(f'{"label":<34}{"share of all brain voxels":>27}{"median share per subject":>26}{"subjects with none":>20}')
    for i, name in enumerate(labels):
        print(f'{i} {name:<32}{100 * pooled[i]:>26.3g}%{100 * np.median(per_subject[:, i]):>25.3g}%'
              f'{int((C[:, i] == 0).sum()):>20}')
    print('(background here means brain voxels with no tumor label; voxels outside the brain are not counted)')
    outside = sum(summary[c]['labelled_outside_brain'] for c in cases)
    print(f'labelled voxels with all four channels 0: {outside} (counted with the brain voxels)')

    volumes = {r: np.array([C[k, list(ids)].sum() for k in range(len(cases))]) / 1000.0   # 1 mm^3 voxels -> mL
               for r, ids in msd.REGIONS.items()}
    for r, v in volumes.items():
        print(f'{msd.REGION_NAMES[r]} ({r}): median {np.median(v):.3g} mL, 5-95% range '
              f'{np.percentile(v, 5):.3g}-{np.percentile(v, 95):.3g} mL, empty in {int((v == 0).sum())} subjects')

    fig, axes = plt.subplots(1, 3, figsize=(19, 5), gridspec_kw={'width_ratios': [1, 1, 1.4]})
    names = [f'{i} {labels[i]}' for i in (1, 2, 3)]
    ax = axes[0]
    bars = ax.bar(names, 100 * pooled[1:], color=LABEL_COLORS[1:])
    ax.bar_label(bars, labels=[f'{100 * v:.3g}%' for v in pooled[1:]], padding=2)
    ax.set_ylim(0, 1.15 * 100 * pooled[1:].max())
    ax.set_ylabel('share of all brain voxels (%)')
    ax.set_title(f'Tumor labels among brain voxels, {len(cases)} subjects pooled\n'
                 f'(background, i.e. no tumor label: {100 * pooled[0]:.3g}%)')
    ax.tick_params(axis='x', labelsize=9)
    ax = axes[1]
    missing = (C[:, 1:] == 0).sum(0)
    bars = ax.bar(names, missing, color=LABEL_COLORS[1:])
    ax.bar_label(bars, labels=[str(int(m)) for m in missing], padding=2)
    ax.set_ylim(0, max(1, 1.15 * missing.max()))
    ax.set_ylabel('number of subjects')
    ax.set_title(f'Subjects with no voxels of the label (of {len(cases)})')
    ax.tick_params(axis='x', labelsize=9)
    ax = axes[2]
    bins = np.logspace(-2, 3, 41)
    for (r, v), color in zip(volumes.items(), ['#f6c85f', '#6f4e7c', '#ca472f']):
        ax.hist(v[v > 0], bins=bins, histtype='step', lw=2, color=color,
                label=f'{msd.REGION_NAMES[r]} ({r}); {int((v == 0).sum())} subjects with none, not shown')
    ax.set_xscale('log')
    ax.set_xlabel('region volume (mL)')
    ax.set_ylabel('number of subjects')
    ax.set_title('Size of the scored tumor regions per subject')
    ax.legend(fontsize=8, loc='upper center', bbox_to_anchor=(0.5, -0.17))
    _save_show(fig, path)


def intensities(cache: str | Path, cases: list[str], channels=msd.CHANNELS,
                path: str | Path | None = None) -> None:
    '''Brain-voxel intensity distributions of a few subjects, raw and after
    per-subject, per-channel standardization over non-zero voxels (``msd.channel_stats``).
    '''
    fig, axes = plt.subplots(4, 2, figsize=(13, 13))
    for case in cases:
        c = msd.load_case(Path(cache) / f'{case}.npz')
        x = c['image'].astype(np.float32)
        brain = (x != 0).any(-1)
        stats = msd.channel_stats(x)
        for k in range(len(channels)):
            v = x[..., k][brain]
            z = (v[v != 0] - stats['mean'][k]) / stats['std'][k]
            if np.array_equal(v, np.round(v)):      # whole-number bin edges for integer intensities
                width = max(1, int(np.ceil(v.max() / 150)))
                bins = np.arange(-0.5, v.max() + width, width)
            else:
                bins = np.linspace(min(0.0, v.min()), v.max(), 151)
            axes[k, 0].hist(v, bins=bins, histtype='step', density=True, label=case)
            axes[k, 1].hist(z, bins=np.linspace(-4, 6, 101), histtype='step', density=True, label=case)
    for k, ch in enumerate(channels):
        axes[k, 0].set_xlabel(f'{ch} intensity (arbitrary units)')
        axes[k, 1].set_xlabel(f'{ch}, standardized: standard deviations from the subject\'s mean (dimensionless)')
        axes[k, 0].set_ylabel('density (per intensity unit)')
        axes[k, 1].set_ylabel('density (per standard deviation)')
    handles, subjects = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, subjects, title='subject', loc='upper left', bbox_to_anchor=(1.0, 0.95))
    axes[0, 0].set_title('raw intensities')
    axes[0, 1].set_title('after per-subject, per-channel standardization (voxels with signal)')
    fig.suptitle(f'Distributions of brain-voxel intensities for {len(cases)} training subjects')
    _save_show(fig, path)


def brain_sizes(summary: dict, crops=(96, 128), path: str | Path | None = None) -> None:
    '''Histogram of the brain bounding-box size along each axis, with lines at the training crops.'''
    sizes = np.array([summary[c]['cropped_shape'] for c in sorted(summary)])
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    bins = np.arange(sizes.min() - 2, sizes.max() + 4, 2)
    for a, name in enumerate(['x (left-right)', 'y (back-front)', 'z (bottom-top)']):
        ax.hist(sizes[:, a], bins=bins, histtype='step', lw=2, label=name)
    for crop, ls in zip(crops, [':', '--', '-.']):
        ax.axvline(crop, color='k', ls=ls, label=f'{crop}-voxel training crop')
    ax.set_xlabel('size of the brain bounding box (voxels of 1 mm)')
    ax.set_ylabel('number of subjects')
    ax.set_title('Brain bounding-box size per axis, all subjects')
    ax.legend(loc='upper left', bbox_to_anchor=(1.02, 1), borderaxespad=0)
    _save_show(fig, path)
    for a, name in enumerate('xyz'):
        print(f'{name}: median {np.median(sizes[:, a]):.0f}, range {sizes[:, a].min()}-{sizes[:, a].max()} voxels; '
              + '; '.join(f'{(sizes[:, a] > c).mean():.0%} of subjects larger than {c}' for c in crops))


def fingerprint_pairs(cache: str | Path, pairs: list, best: np.ndarray, threshold: float,
                      n_show: int = 4, path: str | Path | None = None) -> None:
    '''Left: each case's highest fingerprint correlation with any other case
    (``brats21.similar_pairs``). Right: FLAIR at the middle axial slice for
    the ``n_show`` most similar pairs, to judge by eye whether they are the same scan.
    '''
    show = pairs[:n_show]
    fig = plt.figure(figsize=(6 + 4 * max(len(show), 1), 8))
    grid = fig.add_gridspec(2, 1 + max(len(show), 1), width_ratios=[1.5] + [1] * max(len(show), 1))
    ax = fig.add_subplot(grid[:, 0])
    ax.hist(best, bins=np.linspace(min(best.min(), threshold) - 0.01, max(1.0, best.max()) + 1e-6, 61), color='0.5',
            label='cases')
    ax.axvline(threshold, color='k', ls='--', label=f'threshold for listing a pair ({threshold})')
    ax.set_xlabel('highest correlation with any other case (dimensionless)')
    ax.set_ylabel('number of cases')
    ax.set_title('FLAIR fingerprint: closest other case')
    ax.legend(loc='upper left', fontsize=9)
    for k, (a, b, r) in enumerate(show):
        for row, case in enumerate((a, b)):
            c = msd.load_case(Path(cache) / f'{case}.npz')
            img = c['image'][..., 0].astype(np.float32)
            sl = img[:, :, img.shape[2] // 2]
            sub = fig.add_subplot(grid[row, 1 + k])
            sub.imshow(sl.T, origin='lower', cmap='gray', vmin=0,
                       vmax=np.percentile(sl[sl != 0], 99.5) if (sl != 0).any() else 1)
            sub.set_title(f'{case}' + (f'\ncorrelation {r:.3f}' if row == 0 else ''), fontsize=9)
            sub.set_xlabel('x (voxels of 1 mm)')
            sub.set_ylabel('y (voxels of 1 mm)')
    fig.suptitle('Possible copies of the same scan: FLAIR at the middle axial slice of the brain box\n'
                 '(gray scale: FLAIR intensity in arbitrary units, from 0 to each slice\'s 99.5th percentile)')
    _save_show(fig, path)
