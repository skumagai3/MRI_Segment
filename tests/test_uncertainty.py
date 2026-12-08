import json

import numpy as np
import pytest

from mri_segment import uncertainty as unc
from mri_segment.predict import predict_subject

REGIONS = {'WT': (1, 2, 3), 'TC': (2, 3), 'ET': (3,)}


def random_scores(shape, seed, n_classes=4):
    z = np.random.default_rng(seed).normal(size=(*shape, n_classes)) * 3
    e = np.exp(z - z.max(-1, keepdims=True))
    return (e / e.sum(-1, keepdims=True)).astype(np.float32)


def test_identical_members_have_no_mutual_information():
    s = random_scores((5, 6, 7), 0)
    m = unc.measures([s, s, s])
    np.testing.assert_allclose(m['mutual_information'], 0, atol=1e-6)
    np.testing.assert_allclose(m['predictive'], unc.entropy(s), atol=1e-6)
    for r in REGIONS:
        np.testing.assert_allclose(m['regions'][r]['mutual_information'], 0, atol=1e-6)


def test_mutual_information_is_mean_kl_from_the_mean():
    members = [random_scores((4, 4, 4), k) for k in range(5)]
    m = unc.measures(members)
    p = np.mean(members, 0).astype(np.float64)
    kl = np.mean([np.sum(s * (np.log(s) - np.log(p)), -1) for s in members], 0)
    np.testing.assert_allclose(m['mutual_information'], kl, atol=1e-5)
    assert (m['mutual_information'] >= 0).all()


def test_two_extreme_cases():
    # Members agree on 50/50 between two classes: H = E = ln 2, I = 0.
    a = np.zeros((1, 1, 1, 4), np.float32)
    a[..., :2] = 0.5
    m = unc.measures([a, a])
    np.testing.assert_allclose([m['predictive'].item(), m['expected'].item(),
                                m['mutual_information'].item()], [np.log(2), np.log(2), 0], atol=1e-6)
    # Members certain but disagreeing: H = ln 2, E = 0, I = ln 2.
    b, c = np.zeros((1, 1, 1, 4), np.float32), np.zeros((1, 1, 1, 4), np.float32)
    b[..., 0], c[..., 1] = 1, 1
    m = unc.measures([b, c])
    np.testing.assert_allclose([m['predictive'].item(), m['expected'].item(),
                                m['mutual_information'].item()], [np.log(2), 0, np.log(2)], atol=1e-6)


def test_region_scores_and_qubrats_map():
    s = random_scores((3, 3, 3), 1)
    rs = unc.region_scores(s, REGIONS)
    np.testing.assert_allclose(rs['WT'], 1 - s[..., 0], atol=1e-6)
    np.testing.assert_allclose(rs['ET'], s[..., 3])
    assert unc.qubrats_map(unc.binary_entropy(np.array(0.5))) == pytest.approx(100)
    assert unc.qubrats_map(unc.binary_entropy(np.array(1.0))) == 0


def test_flip_members_average_to_flip_tta():
    rng = np.random.default_rng(0)
    w = rng.normal(size=(4, 4))

    def model(batch):   # depends on position, so flips change the output
        z = batch @ w + np.linspace(0, 1, batch.shape[1])[None, :, None, None, None]
        e = np.exp(z - z.max(-1, keepdims=True))
        return e / e.sum(-1, keepdims=True)

    x = rng.normal(size=(20, 24, 16, 4)).astype(np.float32)
    kw = dict(crop=(16, 16, 16), margin=4, batch_size=2)
    m = unc.predict_members(unc.flip_members(model), x, **kw)
    assert m['members'] == 8
    np.testing.assert_allclose(m['mean'], predict_subject(model, x, tta='flips', **kw), atol=1e-5)
    assert m['mutual_information'].max() > 0


def test_ece_and_reliability():
    score = np.array([0.05, 0.05, 0.95, 0.95])
    truth = np.array([0, 0, 1, 1], bool)
    c = unc.reliability_counts(score, truth, bins=10)
    assert unc.ece(c) == pytest.approx(0.05)
    q, f, n = unc.reliability_curve(c)
    assert n.sum() == 4 and f[0] == 0 and f[9] == 1
    # Sums over subjects give the same result as one pooled call.
    both = unc.add_counts(unc.reliability_counts(score[:2], truth[:2], bins=10),
                          unc.reliability_counts(score[2:], truth[2:], bins=10))
    assert unc.ece(both) == pytest.approx(unc.ece(c))
    # Score 0 lands in the first bin, score 1 in the last.
    c = unc.reliability_counts(np.array([0.0, 1.0]), np.array([0, 1], bool), bins=4)
    assert c['count'].tolist() == [1, 0, 0, 1]


def test_ece_over_a_score_range():
    # 20 bins; the first and last bins are well calibrated, the middle ones are not.
    score = np.array([0.01] * 1000 + [0.3] * 10 + [0.99] * 100)
    truth = np.array([0] * 1000 + [1] * 10 + [1] * 99 + [0])
    c = unc.reliability_counts(score, truth.astype(bool), bins=20)
    assert unc.ece(c, *unc.INTERMEDIATE) == pytest.approx(0.7)       # only the 0.3 bin counts
    assert unc.ece(c) == pytest.approx((1000 * 0.01 + 10 * 0.7 + 100 * 0.0) / 1110, abs=1e-12)
    assert unc.ece(c, 0.0, 1.0) == unc.ece(c)


def qubrats_reference(gt, pred, u, brain, num_points=40):
    '''The official script's make() and AUC, restated with numpy for one region.'''
    eps = np.finfo(np.float32).eps
    pts = np.arange(0.0, 100.0 + float(eps), 100.0 / num_points).tolist()[::-1]   # NumPy 1 behavior
    assert len(pts) == num_points + 1
    gt, pred, brain = gt.astype('float32'), pred.astype('float32'), brain.astype('float32')
    dice, ftp, ftn = [], [], []
    for th in pts:
        m = np.ones_like(u, dtype='float32')
        m[u > th] = 0.0
        g, p = gt * m, pred * m
        inter, union = np.sum(p * g), np.sum(p) + np.sum(g)
        dice.append(1.0 if inter == 0 and union == 0 else 2 * inter / union)
        tp = pred * gt * brain
        ftp.append((tp.sum() - (tp * m).sum()) / (tp.sum() + eps))
        tn = (1 - pred) * (1 - gt) * brain
        ftn.append((tn.sum() - (tn * m).sum()) / (tn.sum() + eps))
    auc = [-np.trapezoid(v, pts) / 100 for v in (dice, ftp, ftn)]   # pts decrease
    return auc, (auc[0] + 1 - auc[1] + 1 - auc[2]) / 3


@pytest.mark.parametrize('seed', [0, 1, 2])
def test_qubrats_matches_the_reference(seed):
    rng = np.random.default_rng(seed)
    shape = (20, 18, 16)
    truth = rng.integers(0, 4, size=shape).astype(np.uint8)
    pred = np.where(rng.random(shape) < 0.7, truth, rng.integers(0, 4, size=shape)).astype(np.uint8)
    brain = rng.random(shape) < 0.9
    u = {r: rng.random(shape) * 100 for r in REGIONS}
    got = unc.qubrats_scores(truth, pred, u, brain, REGIONS)
    for r, ids in REGIONS.items():
        auc, score = qubrats_reference(np.isin(truth, ids), np.isin(pred, ids), u[r], brain)
        assert got[r]['auc_dice'] == pytest.approx(auc[0], abs=1e-6)
        assert got[r]['auc_ftp'] == pytest.approx(auc[1], abs=1e-6)
        assert got[r]['auc_ftn'] == pytest.approx(auc[2], abs=1e-6)
        assert got[r]['score'] == pytest.approx(score, abs=1e-6)


def test_qubrats_perfect_and_useless_maps():
    shape = (10, 10, 10)
    truth = np.zeros(shape, np.uint8)
    truth[2:7, 2:7, 2:7] = 3
    pred = np.zeros(shape, np.uint8)
    pred[3:8, 2:7, 2:7] = 3
    brain = np.ones(shape, bool)
    regions = {'ET': (3,)}
    errors = np.isin(truth, (3,)) != np.isin(pred, (3,))
    # Uncertain (u = 100) exactly on the errors: Dice is 1 below tau = 100, nothing correct removed.
    good = unc.qubrats_scores(truth, pred, {'ET': np.where(errors, 100.0, 0.0)}, brain, regions)['ET']
    assert good['auc_ftp'] == 0 and good['auc_ftn'] == 0 and good['auc_dice'] > 0.99
    # Everything certain: Dice is the plain Dice at every threshold.
    flat = unc.qubrats_scores(truth, pred, {'ET': np.zeros(shape)}, brain, regions)['ET']
    assert flat['auc_dice'] == pytest.approx(0.8)
    assert flat['score'] < good['score']


def test_evaluate_run_softmax_from_saved_predictions(local, tmp_path):
    '''The softmax method reads saved single-pass outputs and needs no model.'''
    from mri_segment.sampler import load_subjects

    out = tmp_path / 'run'
    (out / 'predictions' / 'test').mkdir(parents=True)
    split = tmp_path / 'split.json'
    cases = sorted(json.loads((local / 'stats.json').read_text()))
    split.write_text(json.dumps({'version': 2, 'subjects': {'train': [], 'val': [], 'test': cases}}))
    (out / 'config.json').write_text(json.dumps({
        'data': {'local': str(local), 'split': str(split)}, 'model': {'depth': 3},
        'evaluate': {'crop': [16, 16, 16], 'margin': 4, 'batch_size': 2, 'tta': 'none'}}))
    (out / 'predictions' / 'test' / 'settings.json').write_text(json.dumps({'tta': 'none'}))
    saved_labels = {}
    for s in load_subjects(local, cases):
        onehot = np.eye(4, dtype=np.float16)[np.asarray(s.labels)]
        soft = (0.9 * onehot + 0.025).astype(np.float16)
        soft[0, 0, 0] = [0.5, 0.5, 0, 0]   # a tie in float16: the saved labels decide
        labels = np.asarray(s.labels).copy()
        labels[0, 0, 0] = 1
        saved_labels[s.case] = labels
        np.savez_compressed(out / 'predictions' / 'test' / f'{s.case}.npz', labels=labels, softmax=soft)
    res = unc.evaluate_run(out, 'softmax', save_maps=[cases[0]])
    assert set(res['subjects']) == set(cases)
    for c in cases:
        assert res['subjects'][c]['source'] == 'saved softmax'
        wt = np.isin(np.asarray(load_subjects(local, [c])[0].labels), (1, 2, 3))
        expected = 2 * (wt & (saved_labels[c] > 0)).sum() / (wt.sum() + (saved_labels[c] > 0).sum())
        assert res['subjects'][c]['regions']['WT']['dice'] == pytest.approx(expected)
    with np.load(out / 'uncertainty_maps' / 'softmax' / f'{cases[0]}.npz') as z:
        np.testing.assert_array_equal(z['labels'], saved_labels[cases[0]])
    assert (out / 'test_uncertainty_softmax.json').exists()
    # A second call finds everything done.
    again = unc.evaluate_run(out, 'softmax')
    assert again['subjects'] == json.loads((out / 'test_uncertainty_softmax.json').read_text())['subjects']
    # The per-case QU-BraTS curves are kept, and their summary has the AUCs' thresholds.
    row = res['subjects'][cases[0]]['regions']['WT']
    assert len(row['qubrats_curves']['dice']) == 41 and 'ece_intermediate' in row
    curves = res['summary']['WT']['qubrats_curves']
    assert curves['n'] == len(cases) and len(curves['thresholds']) == 41
    assert np.all(np.asarray(curves['ftp']['q25']) <= np.asarray(curves['ftp']['q75']))
    # Results scored before the curves were kept are scored again; their summary still works.
    path = out / 'test_uncertainty_softmax.json'
    old = json.loads(path.read_text())
    for r in old['subjects'][cases[0]]['regions'].values():
        del r['qubrats_curves'], r['ece_intermediate']
    assert unc.summarize(old['subjects'])['WT']['qubrats_curves']['n'] == len(cases) - 1
    path.write_text(json.dumps(old))
    redone = unc.evaluate_run(out, 'softmax')
    assert 'qubrats_curves' in redone['subjects'][cases[0]]['regions']['WT']
    assert redone['summary']['WT']['qubrats_curves']['n'] == len(cases)


def tiny_run(local, tmp_path):
    '''A run folder with an untrained small network, as train.run would leave it.'''
    from mri_segment import models

    out = tmp_path / 'run'
    out.mkdir()
    split = tmp_path / 'split_run.json'
    cases = sorted(json.loads((local / 'stats.json').read_text()))
    split.write_text(json.dumps({'version': 2, 'subjects': {'train': [], 'val': [], 'test': cases}}))
    (out / 'config.json').write_text(json.dumps({
        'data': {'local': str(local), 'split': str(split)}, 'model': {'depth': 3},
        'evaluate': {'crop': [32, 32, 32], 'margin': 4, 'batch_size': 2, 'tta': 'none'}}))
    models.build({'depth': 3, 'base_filters': 4}).save(out / 'best.keras')
    return out, cases


def test_saved_flips_score_like_scoring_on_the_spot(local, tmp_path):
    out, cases = tiny_run(local, tmp_path)
    direct = unc.evaluate_run(out, 'flips', name='direct')
    saved = unc.save_flips(out)
    assert saved == cases and unc.save_flips(out) == []          # a second call has nothing to do
    with np.load(unc.flips_folder(out) / f'{cases[0]}.npz') as z:
        assert z['mean'].dtype == np.float16 and z['labels'].dtype == np.uint8
        assert set(z.files) == {'labels', 'mean', 'expected_WT', 'expected_TC', 'expected_ET'}
    later = unc.score_saved(out, 'flips', save_maps=[cases[0]])
    for c in cases:
        for r in REGIONS:
            a, b = direct['subjects'][c]['regions'][r], later['subjects'][c]['regions'][r]
            assert b['dice'] == a['dice']                         # same argmax of the float32 mean
            assert b['score'] == pytest.approx(a['score'], abs=0.01)   # float16 rounding of u
            assert b['ece'] == pytest.approx(a['ece'], abs=0.01)
        assert later['subjects'][c]['source'] == 'saved flips'
    assert (out / 'uncertainty_maps' / 'flips' / f'{cases[0]}.npz').exists()


def test_saved_measures_match_measures():
    members = [random_scores((4, 5, 6), k) for k in range(8)]
    m = unc.measures(members)
    s = unc.saved_measures(m['mean'], {r: m['regions'][r]['expected'] for r in REGIONS}, 8)
    for r in REGIONS:
        for k in ('score', 'predictive', 'expected', 'mutual_information'):
            np.testing.assert_allclose(s['regions'][r][k], m['regions'][r][k], atol=1e-6)
    one = unc.saved_measures(members[0])
    np.testing.assert_allclose(one['regions']['WT']['mutual_information'], 0)


def test_score_saved_skips_what_is_not_saved(local, tmp_path):
    out, cases = tiny_run(local, tmp_path)
    unc.save_flips(out, cases=cases[:1])
    r = unc.score_saved(out, 'flips')
    assert list(r['subjects']) == cases[:1]
    assert unc.score_saved(out, 'softmax')['subjects'] == {}   # no saved predictions at all
