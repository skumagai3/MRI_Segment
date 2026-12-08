'''Voxel-wise uncertainty of a segmentation, and two ways to check it.

Several predictions of one subject (the "members": here one plain pass, or
the 8 axis flips of test-time augmentation) give at each voxel i the softmax
outputs s_i^(t) of member t, t = 1..T. From them:

- the mean p_i = (1/T) sum_t s_i^(t), whose argmax is the segmentation;
- predictive entropy H_i = -sum_c p_ic ln p_ic;
- expected entropy E_i = (1/T) sum_t (-sum_c s_ic^(t) ln s_ic^(t));
- mutual information I_i = H_i - E_i, the mean KL divergence of the members
  from their mean: zero when all members agree.

Entropies are in nats. Houlsby et al. introduced H - E as the mutual
information between the output and the model parameters (arXiv:1112.5745,
Eq. 2). With flips the members are not samples of the weights, so I here is
the mutual information between the label and the flip, nothing more.

The BraTS regions (WT, TC, ET) are unions of classes, so each member's score
for a region is the sum of its softmax outputs over the region's classes, and
the same three quantities use the binary entropy. For the QU-BraTS score the
region's predictive entropy is rescaled to [0, 100] (``qubrats_map``).

The softmax outputs are not calibrated probabilities. ``reliability_counts``
and ``ece`` measure how far they are from it (Guo et al., arXiv:1706.04599,
Eqs. 1 and 3). ``qubrats_scores`` is the score of the QU-BraTS 2020 challenge
(Mehta et al., arXiv:2112.10074, Sec. 3, Eq. 1), written from the official
script (github.com/RagMeh11/QU-BraTS, BraTS_Seg_Uncertainty.py), which has no
license and so is not copied here.
'''

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Callable, Iterable

import numpy as np

from deepvoid.predict import symmetries

from .msd import REGIONS, _eta
from .predict import predict_subject

METHODS = ('softmax', 'flips')
QUBRATS_EPS = np.finfo(np.float32).eps   # the official script's guard against 0 / 0


# Members -------------------------------------------------------------------------

def flip_members(predict_fn: Callable[[np.ndarray], np.ndarray]) -> list[Callable]:
    '''The 8 axis flips as separate members: flip the crops, predict, flip back.

    Their mean is what ``predict_subject(..., tta='flips')`` returns.
    '''
    def member(axes):
        spatial = [a + 1 for a in axes]

        def predict(batch):
            p = predict_fn(np.ascontiguousarray(np.flip(batch, spatial)))
            return np.flip(np.asarray(p), spatial)
        return predict

    return [member(axes) for _, axes in symmetries('flips')]


# Uncertainty measures -------------------------------------------------------------

def entropy(p: np.ndarray, axis: int = -1) -> np.ndarray:
    '''Shannon entropy in nats along ``axis``, with 0 ln 0 = 0.'''
    p = np.asarray(p, np.float64)
    return -np.sum(np.where(p > 0, p * np.log(np.where(p > 0, p, 1.0)), 0.0), axis=axis)


def binary_entropy(q: np.ndarray) -> np.ndarray:
    '''Entropy in nats of a two-outcome distribution (q, 1 - q).'''
    q = np.clip(np.asarray(q, np.float64), 0.0, 1.0)
    return entropy(np.stack([q, 1.0 - q], -1))


def region_scores(scores: np.ndarray, regions: dict = REGIONS) -> dict[str, np.ndarray]:
    '''Each region's score: the sum of the softmax outputs of its classes.'''
    return {r: scores[..., list(ids)].sum(-1) for r, ids in regions.items()}


class Moments:
    '''Running sums over members, so that the T score volumes are never held at once.

    ``add`` takes one member's softmax outputs, shape (X, Y, Z, classes);
    ``result`` gives the mean, H, E and I per voxel for the classes and for
    each region.
    '''

    def __init__(self, regions: dict = REGIONS):
        self.regions = regions
        self.n = 0
        self.sum = None
        self.entropy_sum = None
        self.region_sum = {}
        self.region_entropy_sum = {}

    def add(self, scores: np.ndarray) -> None:
        s = np.asarray(scores, np.float32)
        h = entropy(s).astype(np.float32)
        rs = region_scores(s, self.regions)
        if self.n == 0:
            self.sum, self.entropy_sum = s.copy(), h
            self.region_sum = {r: v.astype(np.float32) for r, v in rs.items()}
            self.region_entropy_sum = {r: binary_entropy(v).astype(np.float32) for r, v in rs.items()}
        else:
            self.sum += s
            self.entropy_sum += h
            for r, v in rs.items():
                self.region_sum[r] += v
                self.region_entropy_sum[r] += binary_entropy(v).astype(np.float32)
        self.n += 1

    def result(self) -> dict:
        if self.n == 0:
            raise ValueError('no members added')
        mean = self.sum / self.n
        h = entropy(mean).astype(np.float32)
        e = self.entropy_sum / self.n
        out = {'members': self.n, 'mean': mean, 'predictive': h, 'expected': e,
               'mutual_information': np.maximum(h - e, 0.0), 'regions': {}}
        for r in self.regions:
            q = self.region_sum[r] / self.n
            hr = binary_entropy(q).astype(np.float32)
            er = self.region_entropy_sum[r] / self.n
            out['regions'][r] = {'score': q, 'predictive': hr, 'expected': er,
                                 'mutual_information': np.maximum(hr - er, 0.0)}
        return out


def measures(member_scores: Iterable[np.ndarray], regions: dict = REGIONS) -> dict:
    '''Mean, predictive entropy, expected entropy and mutual information of the members.

    ``member_scores`` yields one (X, Y, Z, classes) array of softmax outputs per
    member. The rounding floor of float32 can make H - E slightly negative where
    it should be 0; it is clipped at 0.
    '''
    m = Moments(regions)
    for s in member_scores:
        m.add(s)
    return m.result()


def predict_members(members: list[Callable], x: np.ndarray, regions: dict = REGIONS,
                    **predict_kw) -> dict:
    '''``measures`` of the members' predictions of one standardized subject.

    Each member is a predict function as ``predict_subject`` takes; the
    keyword arguments (crop, margin, batch_size, n_classes, divisor) go to it.
    '''
    return measures((predict_subject(m, x, tta='none', **predict_kw) for m in members), regions)


def qubrats_map(h: np.ndarray) -> np.ndarray:
    '''A region's binary entropy rescaled to [0, 100], as the QU-BraTS evaluation wants.'''
    return np.clip(100.0 * np.asarray(h, np.float64) / np.log(2.0), 0.0, 100.0)


# Checking the uncertainty --------------------------------------------------------

def reliability_counts(score: np.ndarray, truth: np.ndarray, mask: np.ndarray | None = None,
                       bins: int = 20) -> dict:
    '''Voxel counts, summed scores and summed hits in equal-width score bins.

    Bin b (from 0) holds the scores in (b / bins, (b + 1) / bins]; score 0 goes
    in the first bin. ``truth`` is the reference mask of the region, and only
    voxels in ``mask`` (e.g. the brain) count. The three arrays add up over
    subjects, so a dataset's curve is the sum of its subjects'.
    '''
    score = np.asarray(score, np.float64)
    truth = np.asarray(truth, bool)
    if mask is not None:
        score, truth = score[mask], truth[mask]
    b = np.clip(np.ceil(score.ravel() * bins).astype(int) - 1, 0, bins - 1)
    return {'count': np.bincount(b, minlength=bins).astype(np.int64),
            'score_sum': np.bincount(b, weights=score.ravel(), minlength=bins),
            'hits': np.bincount(b, weights=truth.ravel().astype(np.float64), minlength=bins)}


def add_counts(a: dict | None, b: dict) -> dict:
    '''The sum of two ``reliability_counts`` results (``a`` may be None).'''
    if a is None:
        return {k: np.asarray(v).copy() for k, v in b.items()}
    return {k: np.asarray(a[k]) + np.asarray(b[k]) for k in b}


def reliability_curve(counts: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    '''Mean score, observed fraction in the region, and voxel count per bin (NaN if empty).'''
    n = np.asarray(counts['count'], np.float64)
    with np.errstate(invalid='ignore', divide='ignore'):
        return (np.where(n > 0, np.asarray(counts['score_sum']) / n, np.nan),
                np.where(n > 0, np.asarray(counts['hits']) / n, np.nan), n)


def ece(counts: dict) -> float:
    '''Expected calibration error: sum over bins of (n_b / n) |observed fraction - mean score|.'''
    n = np.asarray(counts['count'], np.float64)
    if n.sum() == 0:
        return float('nan')
    gap = np.abs(np.asarray(counts['hits']) - np.asarray(counts['score_sum']))
    return float(gap.sum() / n.sum())


def _dice(truth: np.ndarray, pred: np.ndarray) -> float:
    inter = float(np.sum(truth & pred))
    union = float(truth.sum() + pred.sum())
    return 1.0 if union == 0 else 2.0 * inter / union


def _trapezoid(y, x) -> float:
    y, x = np.asarray(y, np.float64), np.asarray(x, np.float64)
    return float(np.sum((y[1:] + y[:-1]) / 2 * np.diff(x)))


def qubrats_thresholds(n_points: int = 40) -> np.ndarray:
    '''The script's thresholds: 100, 100 - 100 / n_points, ..., 0 (n_points + 1 values).

    The script builds them with ``np.arange(0, 100 + eps, 100 / n_points)``
    with a float32 ``eps``. Under NumPy 1 that sum is float64 and 100 is
    included; under NumPy 2 it is rounded to float32 100.0 and 100 is left
    out. The 2020 challenge predates NumPy 2, so 100 is included here.
    '''
    return np.linspace(100.0, 0.0, n_points + 1)


def qubrats_curves(truth: np.ndarray, pred: np.ndarray, u: np.ndarray, brain: np.ndarray,
                   n_points: int = 40) -> dict:
    '''Dice, FTP and FTN ratios at each threshold, for one binary region.

    At threshold tau, voxels with u > tau are uncertain. Dice is taken on the
    certain voxels only (1 when the region is empty in both there). The
    filtered true-positive ratio is the fraction of true positives that are
    uncertain, and likewise for true negatives; both count voxels in
    ``brain`` only, as the official script does.
    '''
    truth, pred, brain = (np.asarray(a, bool) for a in (truth, pred, brain))
    u = np.asarray(u, np.float64)
    tp = truth & pred & brain
    tn = ~truth & ~pred & brain
    tp_all, tn_all = float(tp.sum()), float(tn.sum())
    out = {'thresholds': qubrats_thresholds(n_points), 'dice': [], 'ftp': [], 'ftn': []}
    for tau in out['thresholds']:
        certain = u <= tau
        out['dice'].append(_dice(truth & certain, pred & certain))
        out['ftp'].append((tp_all - float((tp & certain).sum())) / (tp_all + QUBRATS_EPS))
        out['ftn'].append((tn_all - float((tn & certain).sum())) / (tn_all + QUBRATS_EPS))
    return {k: np.asarray(v) for k, v in out.items()}


def qubrats_scores(labels_truth: np.ndarray, labels_pred: np.ndarray, u_by_region: dict,
                   brain: np.ndarray, regions: dict = REGIONS, n_points: int = 40) -> dict:
    '''The QU-BraTS 2020 score per region.

    ``u_by_region`` maps each region to its uncertainty map in [0, 100]
    (higher = less certain). For each region, the areas under the Dice, FTP
    and FTN curves over tau / 100 give

        score = (AUC_Dice + (1 - AUC_FTP) + (1 - AUC_FTN)) / 3.
    '''
    out = {}
    for r, ids in regions.items():
        c = qubrats_curves(np.isin(labels_truth, ids), np.isin(labels_pred, ids), u_by_region[r],
                           brain, n_points)
        x = c['thresholds'][::-1] / 100.0
        auc = {k: _trapezoid(c[k][::-1], x) for k in ('dice', 'ftp', 'ftn')}
        out[r] = {'auc_dice': auc['dice'], 'auc_ftp': auc['ftp'], 'auc_ftn': auc['ftn'],
                  'score': (auc['dice'] + (1 - auc['ftp']) + (1 - auc['ftn'])) / 3}
    return out


# Scoring a run ----------------------------------------------------------------------

def subject_result(m: dict, truth: np.ndarray, brain: np.ndarray, regions: dict = REGIONS,
                   bins: int = 20, pred: np.ndarray | None = None) -> dict:
    '''Everything kept for one subject, from ``measures`` and the reference labels.

    The segmentation is ``pred`` if given, otherwise the argmax of the mean.
    '''
    pred = m['mean'].argmax(-1).astype(np.uint8) if pred is None else np.asarray(pred, np.uint8)
    u = {r: qubrats_map(m['regions'][r]['predictive']) for r in regions}
    qb = qubrats_scores(truth, pred, u, brain, regions)
    out = {'members': m['members'], 'regions': {}}
    for r, ids in regions.items():
        t, p, mr = np.isin(truth, ids), np.isin(pred, ids), m['regions'][r]
        counts = reliability_counts(mr['score'], t, brain, bins)
        out['regions'][r] = {
            'dice': _dice(t, p),
            **qb[r],
            'mean_u_predicted': float(u[r][p].mean()) if p.any() else float('nan'),
            'mean_mutual_information_predicted':
                float(mr['mutual_information'][p].mean()) if p.any() else float('nan'),
            'ece': ece(counts),
            'reliability': {k: v.tolist() for k, v in counts.items()},
        }
    return out


def summarize(per_subject: dict, regions: dict = REGIONS) -> dict:
    '''Dataset-level ECE (from the summed bins), and mean and median of the per-subject scores.'''
    from scipy.stats import spearmanr

    out = {}
    for r in regions:
        rows = [s['regions'][r] for s in per_subject.values()]
        counts = None
        for row in rows:
            counts = add_counts(counts, {k: np.asarray(v) for k, v in row['reliability'].items()})
        stats = {}
        for key in ('dice', 'auc_dice', 'auc_ftp', 'auc_ftn', 'score', 'ece', 'mean_u_predicted'):
            v = np.array([row[key] for row in rows], float)
            ok = np.isfinite(v)
            stats[key] = {'mean': float(v[ok].mean()) if ok.any() else None,
                          'median': float(np.median(v[ok])) if ok.any() else None, 'n': int(ok.sum())}
        d = np.array([row['dice'] for row in rows], float)
        u = np.array([row['mean_u_predicted'] for row in rows], float)
        ok = np.isfinite(d) & np.isfinite(u)
        rho = spearmanr(u[ok], d[ok]).statistic if ok.sum() > 2 else float('nan')
        out[r] = {'ece_dataset': ece(counts) if counts is not None else None,
                  'reliability': {k: v.tolist() for k, v in counts.items()} if counts is not None else None,
                  'spearman_u_dice': float(rho), 'spearman_n': int(ok.sum()), **stats}
    return out


def _saved_softmax(out: Path, subjects: str, case: str) -> tuple[np.ndarray, np.ndarray] | None:
    '''Softmax outputs and labels saved by the rescoring (a single pass), if there.

    The saved labels are the argmax of the float32 outputs, before these were
    stored as float16, so they are used as the segmentation: the argmax of the
    float16 values can differ where two classes are within its rounding.
    '''
    folder = out / 'predictions' / subjects
    f, settings = folder / f'{case}.npz', folder / 'settings.json'
    if not f.exists() or not settings.exists():
        return None
    if json.loads(settings.read_text()).get('tta', 'none') != 'none':
        return None
    with np.load(f) as z:
        if 'softmax' not in z.files or 'labels' not in z.files:
            return None
        return np.asarray(z['softmax'], np.float32), np.asarray(z['labels'], np.uint8)


def _score_loop(out: Path, cfg: dict, subjects: str, cases: list[str] | None, path: Path,
                settings: dict, get: Callable, save_maps: Iterable[str], maps_name: str,
                bins: int) -> dict:
    '''Score subjects one at a time, saving the json after each; ``get(subject)``
    returns (measures, segmentation, source) or None to skip the subject.'''
    from .sampler import load_subjects
    from .train import read_split

    split = read_split(cfg['data']['split'])
    todo_cases = list(split[subjects]) if cases is None else list(cases)
    result = json.loads(path.read_text()) if path.exists() else {'subjects': {}}
    result['settings'] = settings
    done = result['subjects']
    todo = [c for c in todo_cases if c not in done]
    print(f'{len(todo_cases) - len(todo)} of {len(todo_cases)} subjects already done; {len(todo)} to do')
    save_maps, skipped, start = set(save_maps), [], time.time()
    for i, s in enumerate(load_subjects(cfg['data']['local'], todo)):
        got = get(s)
        if got is None:
            skipped.append(s.case)
            continue
        m, pred, source = got
        brain = (np.asarray(s.image) != 0).any(-1)
        done[s.case] = subject_result(m, np.asarray(s.labels), brain, bins=bins, pred=pred)
        done[s.case]['source'] = source
        if s.case in save_maps:
            folder = out / 'uncertainty_maps' / maps_name
            folder.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(folder / f'{s.case}.npz', labels=pred,
                                **{f'u_{r}': qubrats_map(v['predictive']).astype(np.float16)
                                   for r, v in m['regions'].items()},
                                **{f'mi_{r}': v['mutual_information'].astype(np.float16)
                                   for r, v in m['regions'].items()})
        result['summary'] = summarize(done)
        tmp = path.with_name(path.name + '.tmp')
        tmp.write_text(json.dumps(result, indent=1))
        tmp.replace(path)
        sc = done[s.case]['regions']
        print(f'{i + 1} of {len(todo)}: {s.case} ' + ', '.join(
            f"{r} Dice {v['dice']:.3g} QU-BraTS {v['score']:.3g}" for r, v in sc.items())
            + f'; {_eta(i + 1, len(todo), start)}', flush=True)
    if skipped:
        print(f'{len(skipped)} subjects have nothing saved to score and were skipped, e.g. {skipped[:3]}')
    if done and 'summary' not in result:
        result['summary'] = summarize(done)
    return result


def evaluate_run(out: str | Path, method: str = 'flips', subjects: str = 'test',
                 cases: list[str] | None = None, name: str | None = None,
                 save_maps: Iterable[str] = (), bins: int = 20) -> dict:
    '''Uncertainty of a run's predictions on one split part, scored per subject.

    Predicts and scores in one go, so with ``'flips'`` the scoring runs on the
    GPU runtime too; :func:`save_flips` and :func:`score_saved` split the two.

    method:
        ``'softmax'``: one plain pass (T = 1, so I = 0 and E = H). Read from
        ``<run>/predictions/<subjects>/<case>.npz`` when the rescoring saved
        softmax outputs there with ``tta='none'``, otherwise predicted. With
        saved outputs, the segmentation is the saved labels.
        ``'flips'``: the 8 axis flips as members; the segmentation is the
        argmax of their mean, as with ``evaluate.tta = 'flips'``.
    cases:
        Only these subjects (e.g. two for a smoke test); default all.
    name:
        Results go to ``<run>/<subjects>_uncertainty_<name>.json``; default
        ``name`` is the method.
    save_maps:
        Cases whose maps are saved to ``<run>/uncertainty_maps/<name>/<case>.npz``
        (per region: u in [0, 100] and the mutual information in nats, float16).

    The json is rewritten after each subject and subjects already in it are
    skipped, so an interrupted run continues where it stopped. The run's
    ``evaluate`` settings (crop, margin, batch size) are used for prediction.
    '''
    from .sampler import standardize

    if method not in METHODS:
        raise ValueError(f'method must be one of {METHODS}, not {method!r}')
    out = Path(out)
    cfg = json.loads((out / 'config.json').read_text())
    ev = cfg['evaluate']
    model = []

    def get(s):
        saved = _saved_softmax(out, subjects, s.case) if method == 'softmax' else None
        if saved is not None:
            return measures([saved[0]]), saved[1], 'saved softmax'
        if not model:
            model.append(_load_best(out))
        x = standardize(np.asarray(s.image), s.mean, s.std)
        fn = model[0].predict_on_batch
        m = predict_members([fn] if method == 'softmax' else flip_members(fn), x, crop=ev['crop'],
                            margin=ev['margin'], batch_size=ev['batch_size'],
                            divisor=2 ** (cfg['model']['depth'] - 1))
        return m, m['mean'].argmax(-1).astype(np.uint8), 'predicted'

    settings = {'method': method, 'subjects': subjects, 'bins': bins,
                'crop': ev['crop'], 'margin': ev['margin'],
                'segmentation': 'saved labels where read from saved predictions, '
                                'otherwise the argmax of the mean over members'}
    return _score_loop(out, cfg, subjects, cases, out / f'{subjects}_uncertainty_{name or method}.json',
                       settings, get, save_maps, name or method, bins)


def _load_best(out: Path):
    from deepvoid.models import main_output
    from .models import load_model
    return main_output(load_model(out / 'best.keras'))


def flips_folder(out: str | Path, subjects: str = 'test') -> Path:
    '''Where :func:`save_flips` puts its files: ``<run>/uncertainty/flips/<subjects>``.'''
    return Path(out) / 'uncertainty' / 'flips' / subjects


def save_flips(out: str | Path, subjects: str = 'test', cases: list[str] | None = None,
               regions: dict = REGIONS) -> list[str]:
    '''Predict each subject with the 8 axis flips and save what scoring needs, nothing scored.

    For each subject, ``<flips_folder>/<case>.npz`` holds

    - ``labels``: uint8 (X, Y, Z), the argmax of the float32 mean over the 8 flips;
    - ``mean``: float16 (X, Y, Z, classes), that mean of the softmax outputs;
    - ``expected_<region>``: float16 (X, Y, Z), the mean over the flips of each
      member's binary entropy for the region (nats).

    With these, :func:`score_saved` gets the region scores, the predictive
    entropy and the mutual information on a CPU runtime, the same as scoring
    on the spot up to float16 rounding. Subjects already saved are skipped.
    Returns the cases saved in this call.
    '''
    from .sampler import load_subjects, standardize
    from .train import read_split

    out = Path(out)
    cfg = json.loads((out / 'config.json').read_text())
    ev = cfg['evaluate']
    folder = flips_folder(out, subjects)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / 'settings.json').write_text(json.dumps({'method': 'flips', 'members': 8, **ev}, indent=1))
    wanted = list(read_split(cfg['data']['split'])[subjects]) if cases is None else list(cases)
    todo = [c for c in wanted if not (folder / f'{c}.npz').exists()]
    print(f'{len(wanted) - len(todo)} of {len(wanted)} subjects already saved; {len(todo)} to do')
    model, start = None, time.time()
    for i, s in enumerate(load_subjects(cfg['data']['local'], todo)):
        if model is None:
            model = _load_best(out)
        x = standardize(np.asarray(s.image), s.mean, s.std)
        m = predict_members(flip_members(model.predict_on_batch), x, regions, crop=ev['crop'],
                            margin=ev['margin'], batch_size=ev['batch_size'],
                            divisor=2 ** (cfg['model']['depth'] - 1))
        tmp = folder / f'{s.case}.tmp.npz'
        np.savez_compressed(tmp, labels=m['mean'].argmax(-1).astype(np.uint8),
                            mean=m['mean'].astype(np.float16),
                            **{f'expected_{r}': v['expected'].astype(np.float16)
                               for r, v in m['regions'].items()})
        tmp.replace(folder / f'{s.case}.npz')
        print(f'{i + 1} of {len(todo)}: {s.case}; {_eta(i + 1, len(todo), start)}', flush=True)
    return todo


def saved_measures(mean: np.ndarray, expected: dict | None = None, members: int = 1,
                   regions: dict = REGIONS) -> dict:
    '''Region measures from a saved mean of softmax outputs and saved expected entropies.

    The region score of the mean is the mean of the members' region scores
    (a sum of classes is linear), so it, its binary entropy (H) and, with the
    saved expected entropy E, the mutual information H - E are recovered
    exactly. Without ``expected`` (one plain pass), E = H and I = 0.
    '''
    mean = np.asarray(mean, np.float32)
    out = {'members': members, 'mean': mean, 'regions': {}}
    for r, q in region_scores(mean, regions).items():
        h = binary_entropy(q).astype(np.float32)
        e = h if expected is None else np.asarray(expected[r], np.float32)
        out['regions'][r] = {'score': q, 'predictive': h, 'expected': e,
                             'mutual_information': np.maximum(h - e, 0.0)}
    return out


def score_saved(out: str | Path, method: str, subjects: str = 'test', cases: list[str] | None = None,
                name: str | None = None, save_maps: Iterable[str] = (), bins: int = 20,
                regions: dict = REGIONS) -> dict:
    '''Score saved predictions on a CPU runtime: no model, no prediction.

    method:
        ``'softmax'``: the plain pass saved by the rescoring in
        ``<run>/predictions/<subjects>`` (softmax outputs and labels, ``tta='none'``).
        ``'flips'``: the files of :func:`save_flips`.

    Subjects with nothing saved are skipped and reported. Results go to the
    same json as :func:`evaluate_run`'s, ``<run>/<subjects>_uncertainty_<name>.json``.
    '''
    if method not in METHODS:
        raise ValueError(f'method must be one of {METHODS}, not {method!r}')
    out = Path(out)
    cfg = json.loads((out / 'config.json').read_text())
    folder = flips_folder(out, subjects)

    def get(s):
        if method == 'softmax':
            saved = _saved_softmax(out, subjects, s.case)
            if saved is None:
                return None
            return saved_measures(saved[0], regions=regions), saved[1], 'saved softmax'
        f = folder / f'{s.case}.npz'
        if not f.exists():
            return None
        with np.load(f) as z:
            m = saved_measures(z['mean'], {r: z[f'expected_{r}'] for r in regions}, 8, regions)
            return m, np.asarray(z['labels'], np.uint8), 'saved flips'

    settings = {'method': method, 'subjects': subjects, 'bins': bins,
                'segmentation': 'saved labels (argmax of the float32 mean over members)'}
    return _score_loop(out, cfg, subjects, cases, out / f'{subjects}_uncertainty_{name or method}.json',
                       settings, get, save_maps, name or method, bins)


# Figures ----------------------------------------------------------------------------

def plot_reliability(results: dict, path: str | Path | None = None, regions: dict = REGIONS) -> None:
    '''Reliability diagrams per region, one line per method.

    ``results`` maps a label (e.g. the method) to the per-region reliability
    counts summed over the subjects of all folds.
    '''
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(regions), figsize=(5 * len(regions), 4.8))
    for ax, r in zip(np.atleast_1d(axes), regions):
        ax.plot([0, 1], [0, 1], color='0.6', ls='--', label='perfect calibration')
        for label, counts in results.items():
            q, f, _ = reliability_curve(counts[r])
            ax.plot(q, f, 'o-', ms=3, label=f'{label} (ECE {ece(counts[r]):.3g})')
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel(f'mean {r} score in bin (summed softmax outputs)')
        ax.set_ylabel(f'fraction of voxels in the reference {r}')
        ax.set_title(f'{r}: brain voxels, equal-width bins')
        ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.15), fontsize=8)
    fig.suptitle('Reliability of the region scores on the held-out cases')
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=110, bbox_inches='tight')
    plt.show()
