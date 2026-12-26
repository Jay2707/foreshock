"""What an on-call engineer experiences: pages, the rule-based baselines, and false-page accounting."""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from .data import METRICS, spans

HOLD = 5  # minutes a rule must stay breached, the usual `for: 5m`
QUIET, REPAGE = 10, 60  # an alert closes after 10 quiet minutes; an open one pages again hourly
GOLDEN = [METRICS.index(m) for m in ("cpu_r", "load_1", "mem_u_e", "disk_u", "eth1_fi", "eth1_fo")]


def held(x: np.ndarray) -> np.ndarray:
    """Lowest value over the last HOLD minutes."""
    return sliding_window_view(np.r_[np.repeat(x[:1], HOLD - 1, 0), x], HOLD, axis=0).min(-1)


def tuned_rule(x: np.ndarray, n_train: int) -> np.ndarray:
    """A strong static baseline: every metric has its own threshold, its 99.9th percentile in training
    plus k standard deviations. Returns the largest k breached, so one sweep tunes the whole rule set."""
    past = x[:int(n_train * 0.7)]
    return held((x - np.quantile(past, 0.999, axis=0)) / np.maximum(past.std(0), 0.01)).max(1)


def template_rule(x: np.ndarray) -> np.ndarray:
    """Off-the-shelf alert: CPU, load, memory, disk or network above 90% of the server's peak."""
    return held(x[:, GOLDEN]).max(1)


def pages(firing: np.ndarray) -> list[int]:
    """Minutes at which a human is paged. A stuck alarm keeps paging, so it cannot hide as one alert."""
    out, last, sent = [], -QUIET - 1, 0
    for s, e in spans(firing):
        if s - last > QUIET:
            out.append(s)
            sent = s
        for t in range(sent + REPAGE, e, REPAGE):
            if t >= s:
                out.append(t)
                sent = t
        last = e - 1
    return out
