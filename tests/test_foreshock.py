import numpy as np
import pytest

from foreshock.alerts import pages, tuned_rule
from foreshock.data import METRICS, load, spans
from foreshock.detector import WINDOW, Detector, calibrate, ewma
from foreshock.faults import FAULTS, inject


@pytest.fixture(scope="module")
def telemetry():
    rng = np.random.default_rng(0)
    t = np.arange(9000)[:, None]
    daily = 0.3 + 0.1 * np.sin(2 * np.pi * t / 1440 + np.arange(38))
    return np.clip(daily + rng.normal(0, 0.02, (9000, 38)), 0, 1)


@pytest.fixture(scope="module")
def detector(telemetry):
    return Detector.fit(telemetry[:6000])


def test_finds_a_fault_and_blames_the_right_metric(telemetry, detector):
    x = telemetry.copy()
    x[8000:] = inject(x[8000:], "Memory leak", 120)
    score = detector.score(x).mean(1)
    assert score[8000:8030].max() > 3 * np.quantile(score[7000:8000], 0.99)
    from foreshock.detector import features
    worst = detector.blame(features(x, detector.mean, detector.std))[8060:8120].mean(0).argsort()[-2:]
    assert {METRICS[i] for i in worst} == {"mem_u", "mem_u_e"}


def test_scores_never_use_the_future(telemetry, detector):
    changed = telemetry.copy()
    changed[7500:] = 1.0
    np.testing.assert_allclose(detector.score(changed)[:7500], detector.score(telemetry)[:7500], atol=1e-6)


def test_calibrating_a_tail_equals_calibrating_everything():
    raw = np.random.default_rng(1).random((WINDOW + 500, 2))
    np.testing.assert_allclose(calibrate(raw, np.zeros(2), start=WINDOW + 77), calibrate(raw, np.zeros(2))[WINDOW + 77:])


def test_ewma_matches_its_definition():
    x, a = np.random.default_rng(2).random((50, 1)), 2 / 6
    want = [x[0, 0]]
    for v in x[1:, 0]:
        want.append(want[-1] + a * (v - want[-1]))
    np.testing.assert_allclose(ewma(x, 5)[:, 0], want)


def test_pages_charge_for_stuck_and_repeat_alarms():
    f = np.zeros(400, bool)
    f[10:20] = True
    f[25:27] = True  # same alert: the gap is under ten minutes
    f[100:230] = True  # stuck for 130 minutes: pages at 100, 160 and 220
    assert pages(f) == [10, 100, 160, 220]


def test_rule_needs_five_breached_minutes():
    x = np.full((2000, 38), 0.2)
    x[1500:1504] = 0.9
    assert tuned_rule(x, 1000)[1500:1510].max() <= 0
    x[1500:1505] = 0.9
    assert tuned_rule(x, 1000)[1504] > 0


@pytest.mark.parametrize("fault", FAULTS)
def test_faults_saturate_on_schedule(fault):
    x = np.full((61, 38), 0.4)
    y = inject(x, fault, 60)
    lead = METRICS.index(next(iter(FAULTS[fault])))
    assert y[58, lead] < 1 and y[59, lead] == pytest.approx(1)
    assert (y >= x).all() and y.max() <= 1


def test_load_reads_the_published_layout(tmp_path):
    for kind, text in {"train": "0,0\n" * 4, "test": "1,1\n" * 6, "test_label": "0\n1\n1\n0\n0\n1\n",
                       "interpretation_label": "1-2:1,2\n5-5:2\n"}.items():
        (tmp_path / kind).mkdir()
        (tmp_path / kind / "m.txt").write_text(text)
    s = load(tmp_path, "m")
    assert s.x.shape == (10, 2) and s.n_train == 4
    assert s.incidents == [(5, 7, [0, 1]), (9, 10, [1])]
    assert spans(np.zeros(3, bool)) == []
