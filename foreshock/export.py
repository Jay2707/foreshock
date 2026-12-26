"""Pack trained models and telemetry for the browser, where web/engine.js runs them unchanged."""
import base64
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.ensemble._iforest import _average_path_length

from .alerts import tuned_rule
from .data import METRICS, load
from .detector import DAY, FAST, HOUR, WINDOW, Detector, calibrate, ewma, features
from .faults import inject

LEAD_IN, LIVE = 60, 300  # quiet minutes before the fault, and minutes of telemetry shipped after its start


def b64(a: np.ndarray, dtype: str) -> str:
    return base64.b64encode(np.asarray(a).astype(dtype).tobytes()).decode()


def pack_forest(forest) -> dict:
    """Flatten to arrays. A node's left child is the next node; leaves have feature -1 and hold path length."""
    feature, value, right, roots, size = [], [], [], [], 0
    for est in forest.estimators_:
        t = est.tree_
        leaf = t.children_left == -1
        assert (t.children_left[~leaf] == np.flatnonzero(~leaf) + 1).all()
        depth = np.zeros(t.node_count)
        for i in np.flatnonzero(~leaf):
            depth[[t.children_left[i], t.children_right[i]]] = depth[i] + 1
        feature.append(np.where(leaf, -1, t.feature))
        value.append(np.where(leaf, depth + _average_path_length(t.n_node_samples), t.threshold))
        right.append(np.where(leaf, 0, t.children_right))
        roots.append(size)
        size += t.node_count
    norm = len(roots) * float(_average_path_length([forest.max_samples_])[0])
    return {"feature": b64(np.concatenate(feature), "i1"), "value": b64(np.concatenate(value), "<f4"),
            "right": b64(np.concatenate(right), "<u2"), "roots": roots, "norm": norm}


def pack_lab(root: Path, name: str, k: dict) -> dict:
    s = load(root, name)
    n = s.n_train
    det = Detector.fit(s.x[:n])
    raw = det.raw_scores(features(s.x, det.mean, det.std))
    firing = (calibrate(raw, det.floor).mean(1) > k["foreshock"]) | (tuned_rule(s.x, n) > k["rule"])
    for a, b, _ in s.incidents:
        firing[max(0, a - 60):b + 60] = True
    cum = np.r_[0, np.cumsum(firing)]
    onset = next(t for t in range(n + 1440, len(s.x) - LIVE) if cum[t + LIVE] == cum[t - LEAD_IN])
    lo = onset - LEAD_IN
    z = np.clip((s.x - det.mean) / det.std, -8, 8)
    past = s.x[:int(n * 0.7)]

    x = s.x[:onset + 120].copy()
    x[onset:] = inject(x[onset:], "Memory leak", 120)
    check = calibrate(det.raw_scores(features(x, det.mean, det.std)), det.floor, start=onset).mean(1)
    return {
        "server": name, "metrics": METRICS, "minute": lo, "leadIn": LEAD_IN,
        "spans": [FAST, HOUR, DAY], "k": k["foreshock"], "kRule": k["rule"],
        "x": b64(s.x[lo:onset + LIVE], "<f4"), "before": b64(s.x[lo - 4:lo], "<f4"),
        "mean": b64(det.mean, "<f8"), "std": b64(det.std, "<f8"),
        "ewma": b64([ewma(z, span)[lo - 1] for span in (FAST, HOUR, DAY)], "<f8"),
        "scores": b64(raw[lo - WINDOW - 60:lo], "<f8"), "floor": det.floor.tolist(),
        "ruleBase": b64(np.quantile(past, 0.999, axis=0), "<f8"), "ruleStd": b64(np.maximum(past.std(0), 0.01), "<f8"),
        "forest": pack_forest(det.forest),
        "net": [{"w": b64(m.weight.detach().numpy(), "<f4"), "b": b64(m.bias.detach().numpy(), "<f4"),
                 "shape": list(m.weight.shape)} for m in det.net if isinstance(m, torch.nn.Linear)],
        "residualScale": b64(det.residual_scale, "<f8"),
        "check": {"fault": "Memory leak", "minutes": 120, "fused": check.round(5).tolist()},
    }


SAMPLE = {"cpu_r": "CPU use", "load_1": "Load", "mem_u_e": "Memory used", "disk_u": "Disk busy", "disk_svc": "Disk wait", "disk_w": "Disk writes",
          "eth1_fi": "Network in", "eth1_fo": "Network out", "tcp_tw": "Closing sockets", "curr_estab": "Connections", "out_rsts": "TCP resets", "retransegs": "Resent packets"}


def sample_csv(root: Path) -> str:
    """A real server's telemetry with one labelled incident, for people without a file to hand."""
    s = load(root, "machine-2-8")
    onset = s.incidents[0][0]
    x = s.x[onset - 2100:onset + 300, [METRICS.index(m) for m in SAMPLE]]
    return "\n".join([",".join(["minute", *SAMPLE.values()])] + [",".join([str(i), *(f"{v:.3f}" for v in r)]) for i, r in enumerate(x)])


def export(root: Path, out: Path, results: dict) -> None:
    out.mkdir(parents=True, exist_ok=True)
    typical = results["faults"]["median_warning"]
    servers = results["faults"]["by_server"]
    name = min(servers, key=lambda s: abs(servers[s] - typical))  # the server closest to the benchmark median, not the best one
    (out / "server.json").write_text(json.dumps(pack_lab(root, name, results["thresholds"])))
    (out / "sample.csv").write_text(sample_csv(root))
    (out / "results.json").write_text(json.dumps(results))
