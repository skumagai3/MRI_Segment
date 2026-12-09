'''Case-by-case analysis of cross-validation scores: tables, failure cases and figures.

Works on the files the scoring code already writes, so nothing is predicted
again:

- ``test_scores.json`` of each fold's run (``train.rescore_run``): per case,
  the confusion matrix of the four classes and the region scores;
- nnU-Net's per-case scores (``nnunet_export.score_fold``), where a fold has
  them;
- for the figures of single cases, the cached case (``msd.cache_all``), our
  saved prediction (``train.evaluate_run``, on the brain box) and nnU-Net's
  predicted label file (on the original grid).

Volumes are voxel counts. The BraTS images are on a 1 mm isotropic grid, so
one voxel is 1 mm³ and 1000 voxels are 1 cm³.
'''

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from . import brats21, msd

REGIONS = ('WT', 'TC', 'ET')
CATEGORIES = ('region missed', 'false positive in an empty region', 'low WT Dice')
CATEGORY_STYLE = {'region missed': ('C3', 'x'),
                  'false positive in an empty region': ('C1', '^'),
                  'low WT Dice': ('C4', 's')}


def case_table(scores: dict[int, dict], folds: list[dict], nnunet: dict[int, dict] | None = None,
               patient=brats21.patient) -> list[dict]:
    '''One row per held-out case of every fold in ``scores``.

    ``scores`` maps a fold to its ``test_scores.json`` contents; ``folds`` is
    the ``folds`` list of ``folds.json`` (``train`` and ``val`` cases of each
    fold, ``val`` being the held-out ones); ``nnunet`` maps a fold to
    nnU-Net's per-case scores of it (``per_case`` of ``score_fold``), if
    there are any.

    Each row has the fold, the case, its patient (``patient(case)``; by
    default ``brats21.patient``, and for the Decathlon data notebook 03 passes
    the case's brain-mask group, ``msd.case_groups``),
    ``two_scans`` (the patient has more than one scan among all cases),
    ``other_scan_in_training`` (another scan of the patient is in the fold's
    training cases), and for each region R the Dice (``dice_R``), the HD95 of
    the BraTS legacy code in mm (``hd95_R``), the reference and predicted
    voxel counts (``reference_R``, ``predicted_R``) and nnU-Net's Dice
    (``nnunet_dice_R``, NaN where nnU-Net has no score for the case).
    '''
    nnunet = nnunet or {}
    all_cases = [c for f in folds for c in f['val']]
    scans = {}
    for c in all_cases:
        scans[patient(c)] = scans.get(patient(c), 0) + 1
    rows = []
    for fold in sorted(scores):
        train_patients = {patient(c) for c in folds[fold]['train']}
        theirs = nnunet.get(fold, {})
        for case, s in sorted(scores[fold]['subjects'].items()):
            p = patient(case)
            row = {'fold': fold, 'case': case, 'patient': p, 'two_scans': scans.get(p, 1) > 1,
                   'other_scan_in_training': p in train_patients}
            for r in REGIONS:
                g = s['regions'][r]
                row[f'dice_{r}'] = g['dice']
                row[f'hd95_{r}'] = g['hd95_legacy']
                row[f'reference_{r}'] = g['reference_voxels']
                row[f'predicted_{r}'] = g['predicted_voxels']
                row[f'nnunet_dice_{r}'] = theirs[case][r]['dice'] if case in theirs else float('nan')
            rows.append(row)
    return rows


def save_table(rows: list[dict], path: str | Path) -> None:
    '''Write the rows of :func:`case_table` as a CSV file.'''
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def failure_categories(rows: list[dict], wt_dice: float = 0.5) -> dict[str, list[str]]:
    '''The failure categories of each case that has any; a case can have several.

    - ``region missed``: a region the reference has is empty in the prediction;
    - ``false positive in an empty region``: a region the reference lacks is
      predicted;
    - ``low WT Dice``: whole tumor Dice below ``wt_dice``. The default 0.5 is
      our choice, not a standard cut.
    '''
    out = {}
    for row in rows:
        cats = []
        if any(row[f'reference_{r}'] > 0 and row[f'predicted_{r}'] == 0 for r in REGIONS):
            cats.append('region missed')
        if any(row[f'reference_{r}'] == 0 and row[f'predicted_{r}'] > 0 for r in REGIONS):
            cats.append('false positive in an empty region')
        if row['dice_WT'] < wt_dice:
            cats.append('low WT Dice')
        if cats:
            out[row['case']] = cats
    return out


def label_confusion(scores: dict[int, dict], cases: list[str] | None = None) -> tuple[np.ndarray, np.ndarray]:
    '''The summed confusion matrix of the four classes, and its rows normalized.

    Rows are the reference class, columns the predicted class, in the order
    of ``metrics.CLASS_NAMES``. Row ``i`` of the normalized matrix is the
    fraction of reference voxels of class ``i`` given each class. ``cases``
    limits the sum to those cases; all cases of ``scores`` by default.
    '''
    total = np.zeros((4, 4), np.int64)
    for s in scores.values():
        for case, v in s['subjects'].items():
            if cases is None or case in cases:
                total += np.asarray(v['labels']['confusion_matrix'], np.int64)
    n = total.sum(1, keepdims=True)
    return total, np.divide(total, n, out=np.full(total.shape, np.nan), where=n > 0)


def ranked_cases(rows: list[dict], fold: int, ranks=('best', 'median')) -> list[tuple[str, int, int]]:
    '''Cases of a fold at given ranks of our mean Dice over WT, TC and ET.

    Only cases whose reference has all three regions are ranked, so that
    every region is shown and none gets the BraTS value for an empty one.
    Rank 1 is the highest mean Dice. ``ranks`` holds ranks (int) or
    ``'best'`` (rank 1) and ``'median'`` (rank ``(n + 1) // 2``). Returns
    ``(case, rank, n)`` for each, ``n`` being the number of cases ranked.
    '''
    sel = [r for r in rows if r['fold'] == fold and all(r[f'reference_{g}'] > 0 for g in REGIONS)]
    order = sorted(sel, key=lambda r: -np.mean([r[f'dice_{g}'] for g in REGIONS]))
    n = len(order)
    out = []
    for k in ranks:
        rank = 1 if k == 'best' else (n + 1) // 2 if k == 'median' else int(k)
        if not 1 <= rank <= n:
            raise ValueError(f'rank {k!r} is outside 1..{n}')
        out.append((order[rank - 1]['case'], rank, n))
    return out


def _plt():
    import matplotlib.pyplot as plt
    return plt


def _save_show(fig, path):
    plt = _plt()
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=110, bbox_inches='tight')
    plt.show()


def _mark_failures(ax, x, y, cases, failures):
    for cat in CATEGORIES:
        k = [i for i, c in enumerate(cases) if cat in failures.get(c, ())]
        color, marker = CATEGORY_STYLE[cat]
        style = {'color': color} if marker == 'x' else {'facecolors': 'none', 'edgecolors': color}
        ax.scatter(np.asarray(x)[k], np.asarray(y)[k], s=28, marker=marker, linewidths=1.2,
                   label=f'{cat} (any region)', **style)


def plot_fold_spread(rows: list[dict], path: str | Path | None = None) -> None:
    '''Mean Dice of each region per fold, with the mean over folds and ±1 standard deviation across folds.'''
    plt = _plt()
    folds = sorted({r['fold'] for r in rows})
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    for k, reg in enumerate(REGIONS):
        m = np.array([np.mean([r[f'dice_{reg}'] for r in rows if r['fold'] == f]) for f in folds])
        mu, sd = m.mean(), m.std(ddof=1) if len(m) > 1 else 0.0
        ax.plot(folds, m, 'o-', color=f'C{k}', label=f'{msd.REGION_NAMES[reg]} ({reg}): per fold')
        ax.axhline(mu, color=f'C{k}', ls='--', lw=1, label=f'{reg}: mean over folds {mu:.3f}')
        ax.axhspan(mu - sd, mu + sd, color=f'C{k}', alpha=0.12, lw=0, label=f'{reg}: ±1 SD across folds ({sd:.3f})')
    ax.set_xticks(folds)
    ax.set_xlabel('fold')
    ax.set_ylabel('mean Dice over held-out cases (dimensionless)')
    n = [sum(r['fold'] == f for r in rows) for f in folds]
    ax.set_title(f'Mean Dice per fold ({min(n)}-{max(n)} held-out cases each)')
    ax.legend(loc='upper left', bbox_to_anchor=(1.02, 1), borderaxespad=0, fontsize=8)
    _save_show(fig, path)


def plot_dice_vs_volume(rows: list[dict], failures: dict, path: str | Path | None = None) -> None:
    '''Dice of each case against the volume of the reference region (log axis), failures marked.

    Cases whose reference region is empty have no place on a log axis and
    are left out of that panel; their number is in its title.
    '''
    plt = _plt()
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6), sharey=True)
    for ax, reg in zip(axes, REGIONS):
        sel = [r for r in rows if r[f'reference_{reg}'] > 0]
        v = np.array([r[f'reference_{reg}'] for r in sel]) / 1000
        d = np.array([r[f'dice_{reg}'] for r in sel])
        ax.scatter(v, d, s=6, color='0.6', label='held-out case')
        _mark_failures(ax, v, d, [r['case'] for r in sel], failures)
        ax.set_xscale('log')
        ax.set_xlabel(f'reference {reg} volume (cm³)')
        ax.set_title(f'{msd.REGION_NAMES[reg]} ({reg}): {len(sel)} cases\n'
                     f'{len(rows) - len(sel)} with an empty reference left out', fontsize=10)
    axes[0].set_ylabel('Dice (dimensionless)')
    axes[0].set_ylim(-0.03, 1.03)
    axes[-1].legend(loc='upper left', bbox_to_anchor=(1.02, 1), borderaxespad=0, fontsize=8)
    fig.suptitle('Dice per held-out case against the size of the reference region')
    _save_show(fig, path)


def plot_paired_nnunet(rows: list[dict], failures: dict, path: str | Path | None = None) -> None:
    '''Our Dice against nnU-Net's on the cases both have, with the identity line.'''
    plt = _plt()
    sel = [r for r in rows if not np.isnan(r['nnunet_dice_WT'])]
    if not sel:
        print('no cases with nnU-Net scores; nothing to plot')
        return
    folds = ', '.join(str(f) for f in sorted({r['fold'] for r in sel}))
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, reg in zip(axes, REGIONS):
        x = np.array([r[f'nnunet_dice_{reg}'] for r in sel])
        y = np.array([r[f'dice_{reg}'] for r in sel])
        ax.plot([0, 1], [0, 1], 'k-', lw=0.8, label='equal Dice')
        ax.scatter(x, y, s=8, color='0.5', label='held-out case')
        _mark_failures(ax, x, y, [r['case'] for r in sel], failures)
        ax.set_xlim(-0.03, 1.03)
        ax.set_ylim(-0.03, 1.03)
        ax.set_aspect('equal')
        ax.set_xlabel('nnU-Net Dice (dimensionless)')
        ax.set_ylabel('our U-Net Dice (dimensionless)')
        ax.set_title(f'{msd.REGION_NAMES[reg]} ({reg}): mean {y.mean():.3f} vs {x.mean():.3f}', fontsize=10)
    axes[-1].legend(loc='upper left', bbox_to_anchor=(1.02, 1), borderaxespad=0, fontsize=8)
    fig.suptitle(f'Dice per case, our U-Net against nnU-Net (fold {folds}, {len(sel)} cases)')
    _save_show(fig, path)


def plot_et_empty(rows: list[dict], path: str | Path | None = None) -> None:
    '''Predicted enhancing tumor volume in the cases whose reference has none.'''
    plt = _plt()
    sel = sorted((r for r in rows if r['reference_ET'] == 0), key=lambda r: r['predicted_ET'])
    if not sel:
        print('every case has enhancing tumor in its reference; nothing to plot')
        return
    v = np.array([r['predicted_ET'] for r in sel])
    fig, ax = plt.subplots(figsize=(max(6, 0.28 * len(sel) + 3), 4.6))
    ok = v == 0
    ax.scatter(np.flatnonzero(ok), np.zeros(ok.sum()), marker='o', color='C2', zorder=3, clip_on=False,
               label='no ET predicted (Dice 1 by the BraTS rule)')
    ax.bar(np.flatnonzero(~ok), v[~ok], color='C1', label='ET predicted (Dice 0, HD95 374 mm)')
    ax.set_yscale('symlog', linthresh=1)
    ax.set_xticks(range(len(sel)))
    ax.set_xticklabels([f'{r["case"].replace("BraTS-GLI-", "")} (f{r["fold"]})' for r in sel], rotation=90, fontsize=7)
    ax.set_xlabel('case (fold), sorted by predicted volume')
    ax.set_ylabel('predicted ET volume (mm³; symmetric log axis)')
    ax.set_title(f'Cases with no enhancing tumor in the reference: {ok.sum()} of {len(sel)} predicted empty')
    ax.legend(loc='upper left', bbox_to_anchor=(1.02, 1), borderaxespad=0, fontsize=8)
    _save_show(fig, path)


def _focus_slice(masks: list[np.ndarray]) -> int:
    '''The axial slice with the largest area of any of the masks, or the middle one if all are empty.'''
    m = np.zeros(masks[0].shape, bool)
    for a in masks:
        if a is not None:
            m |= a
    area = m.sum((0, 1))
    return int(np.argmax(area)) if area.any() else m.shape[2] // 2


def plot_cases(cases: list[str], cache: str | Path, ours: dict[str, str | Path], nnunet: dict[str, str | Path | None] | None,
               table: dict[str, dict], focus: dict[str, str] | None = None, path: str | Path | None = None,
               channels=('FLAIR', 'T1gd'), row_labels: dict[str, str] | None = None,
               title: str = 'Held-out cases: MRI channels, reference labels and predictions at one axial slice',
               compact: bool = False, scale_bar_mm: float = 50, label_names=brats21.LABELS) -> None:
    '''For each case, one row: two MRI channels, the reference labels, ours and nnU-Net's.

    ``ours`` maps a case to its saved prediction (``.npz``, on the brain box),
    ``nnunet`` to nnU-Net's label file (on the original grid, cropped here to
    the brain box) or None, and ``table`` to its row of :func:`case_table`.
    With ``nnunet=None`` the nnU-Net column is left out (e.g. the Decathlon
    folds, which nnU-Net hasn't predicted here). ``label_names`` names labels
    1 to 3 in the legend (``msd.LABELS`` for the Decathlon data).
    The axial slice shown is the one where the reference and our prediction
    together have the most of the region ``focus[case]`` (WT by default).
    ``row_labels`` adds a line above a case's name at the left of its row
    (e.g. its rank); ``title`` is the figure title.

    With ``compact``, a version for a README: narrower gaps between the
    panels, no intensity colorbars (the intensities are in arbitrary units)
    and no axis ticks, with a scale bar of ``scale_bar_mm`` (mm) in each
    row's first panel instead. All panels of a row share the same scale.
    '''
    import nibabel as nib
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    from .figures import LABEL_COLORS
    plt = _plt()
    focus = focus or {}
    cmap = ListedColormap(LABEL_COLORS)
    columns = 5 if nnunet is not None else 4
    width = (16.5 if compact else 23) * columns / 5
    fig, axes = plt.subplots(len(cases), columns, figsize=(width, (3.9 if compact else 4.4) * len(cases)),
                             squeeze=False)
    for row, case in zip(axes, cases):
        c = msd.load_case(Path(cache) / f'{case}.npz')
        x, y, box = c['image'], c['labels'], c['box']
        with np.load(ours[case]) as f:
            mine = f['labels']
        if mine.shape != y.shape:
            raise ValueError(f'{case}: prediction {mine.shape}, labels {y.shape}')
        theirs = None
        if nnunet is not None and nnunet.get(case) is not None and Path(nnunet[case]).exists():
            full = np.asarray(nib.load(nnunet[case]).dataobj).astype(np.uint8)
            theirs = full[tuple(slice(int(a), int(b)) for a, b in box)]
        reg = focus.get(case, 'WT')
        masks = msd.region_masks(y)
        z = _focus_slice([masks[reg], msd.region_masks(mine)[reg]])
        extent = [box[0][0], box[0][1], box[1][0], box[1][1]]
        brain = (x[:, :, z] != 0).any(-1)
        for k, ch in enumerate(channels):
            img = x[:, :, z, msd.CHANNELS.index(ch)].astype(np.float32)
            vmax = np.percentile(img[brain], 99.5) if brain.any() else 1
            im = row[k].imshow(img.T, origin='lower', cmap='gray', vmin=0, vmax=vmax, extent=extent)
            if not compact:
                fig.colorbar(im, ax=row[k], fraction=0.046, pad=0.02, label='intensity (arbitrary units)')
            row[k].set_title(f'{ch}', fontsize=10)
        flair = x[:, :, z, 0].astype(np.float32)
        vmax = np.percentile(flair[brain], 99.5) if brain.any() else 1
        t = table[case]

        def d(key):
            return ', '.join(f'{r} {t[f"{key}{r}"]:.2f}' for r in REGIONS)
        shown = [('reference', y), ('our U-Net', mine)] + ([('nnU-Net', theirs)] if nnunet is not None else [])
        for k, (name, lab) in enumerate(shown, start=2):
            ax = row[k]
            if lab is None:
                ax.text(0.5, 0.5, 'no nnU-Net prediction\nfor this fold', ha='center', va='center',
                        transform=ax.transAxes)
                ax.set_title(name, fontsize=10)
                ax.axis('off')
                continue
            ax.imshow(flair.T, origin='lower', cmap='gray', vmin=0, vmax=vmax, extent=extent)
            ax.imshow(lab[:, :, z].T, origin='lower', cmap=cmap, vmin=-0.5, vmax=3.5, alpha=0.6,
                      interpolation='nearest', extent=extent)
            panel_title = name
            if name == 'our U-Net':
                panel_title += f'\nDice {d("dice_")}'
            elif name == 'nnU-Net':
                panel_title += f'\nDice {d("nnunet_dice_")}'
            else:
                panel_title += '\nvoxels ' + ', '.join(f'{r} {t[f"reference_{r}"]}' for r in REGIONS)
            ax.set_title(panel_title, fontsize=10)
        label = f'{row_labels[case]}\n' if row_labels and case in row_labels else ''
        if compact:
            row[0].set_ylabel(f'{label}{case}\nfold {t["fold"]}, axial slice z = {box[2][0] + z} mm')
            for ax in row:
                ax.set_xticks([])
                ax.set_yticks([])
            x0, y0 = extent[0] + 6, extent[2] + 6
            row[0].plot([x0, x0 + scale_bar_mm], [y0, y0], color='w', lw=3, solid_capstyle='butt')
            row[0].text(x0 + scale_bar_mm / 2, y0 + 3, f'{scale_bar_mm:g} mm', color='w', ha='center',
                        va='bottom', fontsize=9)
        else:
            row[0].set_ylabel(f'{label}{case}\nfold {t["fold"]}, z = {box[2][0] + z} mm\ny (mm)')
            for ax in row:
                ax.set_xlabel('x (mm)')
    axes[0][-1].legend(handles=[Patch(color=LABEL_COLORS[i], label=label_names[i]) for i in (1, 2, 3)],
                       loc='upper left', bbox_to_anchor=(1.02, 1), borderaxespad=0, fontsize=9,
                       title='labels (over FLAIR)')
    fig.suptitle(title)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.3 / fig.get_figheight()),   # room for the title above the first row
                     w_pad=0.3 if compact else None)
    if path:
        fig.savefig(path, dpi=110, bbox_inches='tight')
    plt.show()
