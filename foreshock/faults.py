"""Slow-burn faults grafted onto real held-out telemetry, so the minute of failure is known exactly.

Each fault drives its metrics from wherever the server is towards 1.0, the highest level that server
ever recorded. Failure is the minute the leading metric gets there.
"""
import numpy as np

from .data import METRICS

# metric: (share of the distance to saturation at failure, shape of the climb)
FAULTS = {
    "Memory leak": {"mem_u_e": (1, "line"), "mem_u": (1, "line"), "disk_r": (0.4, "late"), "cpu_r": (0.2, "late")},
    "Disk stall": {"disk_u": (1, "line"), "disk_svc": (0.8, "curve"), "disk_wa": (0.8, "curve"),
                   "disk_q": (0.6, "late"), "load_1": (0.5, "curve")},
    "Connection leak": {"tcp_use": (1, "line"), "curr_estab": (1, "line"), "tcp_tw": (0.5, "curve")},
    "Retry storm": {"retransegs": (1, "storm"), "tcp_timeouts": (0.9, "storm"), "out_rsts": (0.7, "storm"),
                    "active_opens": (0.5, "storm"), "out_segs": (0.4, "storm")},
    "Runaway CPU": {"cpu_r": (1, "line"), "load_1": (0.9, "line"), "load_5": (0.7, "curve"), "load_15": (0.5, "curve")},
}
SHAPES = {
    "line": lambda p: p,
    "curve": lambda p: p**2,
    "late": lambda p: p**4,
    "storm": lambda p: np.expm1(4 * p) / np.expm1(4),
}
MINUTES = (30, 60, 120, 240)  # onset to failure


def inject(x: np.ndarray, fault: str, minutes: int) -> np.ndarray:
    """Return x with the fault starting at its first row and failing at row `minutes`."""
    p = np.clip(np.arange(1, len(x) + 1) / minutes, 0, 1)
    out = x.copy()
    for metric, (share, shape) in FAULTS[fault].items():
        j = METRICS.index(metric)
        out[:, j] += share * SHAPES[shape](p) * (1 - x[:, j])
    return out
