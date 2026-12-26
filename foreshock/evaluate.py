"""Benchmark on the twenty HELD_OUT servers.

Foreshock's design and page threshold come from the eight DEV servers. Every baseline instead gets the
best threshold hindsight can find on HELD_OUT itself at Foreshock's false-page rate, so any gap is a floor.
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from .alerts import pages, template_rule, tuned_rule
from .data import DEV, HELD_OUT, METRICS, SERVERS, load
from .detector import WINDOW, Detector, calibrate, features
from .faults import FAULTS, MINUTES, inject

BUDGET = 1.0  # false pages per server per day allowed when choosing Foreshock's threshold on DEV
SUSTAINED = 10  # minutes; shorter incidents are reported separately
STARTS = 4  # fault injections per server, fault type and speed
SYSTEMS = {
    "Template 90% rule": "template",
    "Tuned per-metric rules": "rule",
    "Isolation Forest alone": "forest",
    "Autoencoder alone": "autoencoder",
    "Both models": "static",
    "+ drift-aware features": "drift",
    "+ rolling baseline = Foreshock": "foreshock",
    "Foreshock without the autoencoder": "no_autoencoder",
    "Foreshock without the forest": "no_forest",
}


def analyse(args: tuple[Path, str]) -> dict:
    """Everything measured on one server, trained on its unlabelled first half only."""
    root, name = args
    torch.set_num_threads(1)
    s = load(root, name)
    n = s.n_train
    basic, det = Detector.fit(s.x[:n], drift_aware=False), Detector.fit(s.x[:n])
    plain, drift, full = basic.score(s.x, adaptive=False), det.score(s.x, adaptive=False), det.score(s.x)
    scores = {
        "template": template_rule(s.x), "rule": tuned_rule(s.x, n),
        "forest": plain[:, 0], "autoencoder": plain[:, 1], "static": plain.mean(1),
        "drift": drift.mean(1), "foreshock": full.mean(1),
        "no_autoencoder": full[:, 0], "no_forest": full[:, 1],
    }
    return {
        "name": name,
        "scores": {k: v[n:] for k, v in scores.items()},
        "incidents": [(a - n, b - n) for a, b, _ in s.incidents],
        "blame": blame_ranks(det, s),
    }


def blame_ranks(det: Detector, s) -> list[dict]:
    """Does the autoencoder point at the metrics engineers later blamed?"""
    b = det.blame(features(s.x, det.mean, det.std))
    out = []
    for start, end, truth in s.incidents:
        if truth and end - start >= SUSTAINED:
            order = np.argsort(-b[start:end].mean(0))
            out.append({"top1": bool(order[0] in truth), "top3": float(np.isin(order[:3], truth).mean()),
                        "chance": len(truth) / len(METRICS)})
    return out


def measure(runs: list[dict], system: str, k: float) -> dict:
    """False pages per server-day outside incidents, and minutes from onset to first alarm inside them."""
    false, days, delay, length = 0, 0.0, [], []
    for r in runs:
        firing = r["scores"][system] > k
        quiet = np.ones(len(firing), bool)
        for a, b in r["incidents"]:
            quiet[a:b + 30] = False  # recovery is not a false alarm
            hit = np.flatnonzero(firing[a:b])
            delay.append(hit[0] if len(hit) else np.inf)
            length.append(b - a)
        false += len(pages(firing & quiet))
        days += quiet.sum() / 1440
    return {"k": float(k), "pages_per_day": false / days, "delay": np.array(delay), "length": np.array(length)}


def recall(m: dict, within: float = np.inf) -> float:
    long = m["length"] >= SUSTAINED
    return float((m["delay"][long] < within).mean())


def sweep(runs: list[dict], system: str) -> list[dict]:
    grid = np.linspace(0.5, 1.0, 50, endpoint=False) if system == "template" else np.geomspace(0.3, 60, 80)
    return [measure(runs, system, k) for k in grid]


def best_threshold(runs: list[dict], system: str, budget: float) -> float:
    """Highest recall at or under `budget` false pages per server per day."""
    return max((m for m in sweep(runs, system) if m["pages_per_day"] <= budget), key=recall)["k"]


def interval(runs: list[dict], stat, rounds: int = 1000) -> list[float]:
    """95% bootstrap interval, resampling whole servers because incidents on one server are related."""
    rng = np.random.default_rng(0)
    draws = [stat([runs[i] for i in rng.integers(len(runs), size=len(runs))]) for _ in range(rounds)]
    return np.quantile(draws, [0.025, 0.975]).round(4).tolist()


def inject_faults(args: tuple[Path, str, float, float]) -> list[dict]:
    """Break one server many times over and record when each system pages."""
    root, name, k, k_rule = args
    torch.set_num_threads(1)
    s = load(root, name)
    det = Detector.fit(s.x[:s.n_train])
    raw = det.raw_scores(features(s.x, det.mean, det.std))
    clean = {
        "foreshock": calibrate(raw, det.floor).mean(1) > k,
        "rule": tuned_rule(s.x, s.n_train) > k_rule,
        "template": template_rule(s.x) > 0.9,
    }
    busy = clean["foreshock"] | clean["rule"]
    for a, b, _ in s.incidents:
        busy[max(0, a - 60):b + 60] = True
    # Start only where a clean run would stay silent, so no lead time is ever a lucky false alarm.
    cum, longest = np.r_[0, np.cumsum(busy)], max(MINUTES)
    starts = np.arange(s.n_train + 60, len(s.x) - longest)
    starts = starts[cum[starts + longest] - cum[starts - 60] == 0]
    rng, out = np.random.default_rng(7), []
    for fault in FAULTS:
        for minutes in MINUTES:
            for t in rng.choice(starts, min(STARTS, len(starts)), replace=False):
                x = s.x[:t + minutes].copy()
                x[t:] = inject(x[t:], fault, minutes)
                past = max(0, t - 5 * WINDOW)  # enough history for the slowest average to settle
                new = det.raw_scores(features_tail(x, det, past, t))
                fused = calibrate(np.r_[raw[:t], new], det.floor, start=t).mean(1) > k
                fired = {"foreshock": fused, "rule": tuned_rule(x, s.n_train)[t:] > k_rule,
                         "template": template_rule(x)[t:] > 0.9}
                row = {"server": name, "fault": fault, "minutes": minutes}
                for system, f in fired.items():
                    hit = np.flatnonzero(f)
                    row[system] = int(minutes - hit[0]) if len(hit) else 0  # warning before failure
                row["template_was_on"] = bool(clean["template"][t - 1])
                out.append(row)
    return out


def features_tail(x: np.ndarray, det: Detector, past: int, t: int) -> np.ndarray:
    return features(x[past:], det.mean, det.std)[t - past:]


def curve_points(runs: list[dict], system: str) -> list[list[float]]:
    pts = sorted((m["pages_per_day"], recall(m)) for m in sweep(runs, system))
    best, out = 0.0, []
    for p, r in pts:  # upper envelope: the best recall available at or below each page rate
        if r > best and p <= 4:
            best = r
            out.append([round(p, 3), round(r, 4)])
    return out


def benchmark(root: Path) -> dict:
    with ProcessPoolExecutor() as pool:
        by_name = {r["name"]: r for r in pool.map(analyse, [(root, s) for s in SERVERS])}
        dev, test = [by_name[s] for s in DEV], [by_name[s] for s in HELD_OUT]
        k = {"template": 0.9, "foreshock": best_threshold(dev, "foreshock", BUDGET)}
        budget = measure(test, "foreshock", k["foreshock"])["pages_per_day"]
        k |= {s: best_threshold(test, s, budget) for s in SYSTEMS.values() if s not in k}
        faults = [row for rows in pool.map(inject_faults, [(root, s, k["foreshock"], k["rule"]) for s in HELD_OUT])
                  for row in rows]

    at = {system: measure(test, system, k[system]) for system in SYSTEMS.values()}
    long = at["foreshock"]["length"] >= SUSTAINED
    ours, rule = at["foreshock"]["delay"], at["rule"]["delay"]
    both = long & np.isfinite(ours) & np.isfinite(rule)
    lead = rule[both] - ours[both]
    rate = at["foreshock"]["pages_per_day"] / 1440
    blame = [b for r in test for b in r["blame"]]
    warn = {s: np.array([f[s] for f in faults]) for s in ("foreshock", "rule")}
    fresh = [f for f in faults if not f["template_was_on"]]

    def recall_gap(runs):
        return recall(measure(runs, "foreshock", k["foreshock"])) - recall(measure(runs, "rule", k["rule"]))

    def slice_faults(key, value):
        rows = [f for f in faults if f[key] == value]
        fresh = [f for f in rows if not f["template_was_on"]]
        out = {"name": value, "runs": len(rows)}
        for system, use in (("foreshock", rows), ("rule", rows), ("template", fresh)):
            w = np.array([f[system] for f in use])
            out[system] = {"warning": float(np.median(w)), "caught": float((w > 0).mean())}
        return out

    return {
        "data": {"servers": len(SERVERS), "held_out": len(HELD_OUT), "incidents": int(len(long)),
                 "sustained": int(long.sum()), "server_days": round(sum(len(r["scores"]["rule"]) for r in test) / 1440)},
        "thresholds": k,
        "systems": [
            {"name": label, "key": s, "pages_per_day": at[s]["pages_per_day"], "recall": recall(at[s]),
             "recall_30min": recall(at[s], 30), "recall_short": float(np.isfinite(at[s]["delay"][~long]).mean()),
             "median_delay": float(np.median(at[s]["delay"][long & np.isfinite(at[s]["delay"])])),
             "recall_ci": interval(test, lambda runs, s=s: recall(measure(runs, s, k[s])), 200),
             "curve": curve_points(test, s)}
            for label, s in SYSTEMS.items()
        ],
        "recall_gap_ci": interval(test, recall_gap, 200),
        "random_pager_recall": float((1 - np.exp(-rate * at["foreshock"]["length"][long])).mean()),
        "real_lead": {
            "delays": {s: [int(d) if np.isfinite(d) else None for d in at[s]["delay"][long]] for s in ("foreshock", "rule")},
            "median": float(np.median(lead)), "mean": float(lead.mean()),
            "only_foreshock": int((long & np.isfinite(ours) & ~np.isfinite(rule)).sum()),
            "only_rule": int((long & ~np.isfinite(ours) & np.isfinite(rule)).sum()),
            "neither": int((long & ~np.isfinite(ours) & ~np.isfinite(rule)).sum()),
        },
        "faults": {
            "runs": len(faults), "median_warning": float(np.median(warn["foreshock"])),
            "median_rule_warning": float(np.median(warn["rule"])),
            "median_earlier": float(np.median(warn["foreshock"] - warn["rule"])),
            "earlier_ci": fault_interval(faults, "rule"),
            "caught": float((warn["foreshock"] > 0).mean()), "rule_caught": float((warn["rule"] > 0).mean()),
            "sooner_than_rule": float((warn["foreshock"] > warn["rule"]).mean()),
            # Runs where the 90% rule was already stuck on before the fault say nothing about its lead time.
            "template": {"runs": len(fresh), "median_warning": float(np.median([f["template"] for f in fresh])),
                         "caught": float(np.mean([f["template"] > 0 for f in fresh])),
                         "median_earlier": float(np.median([f["foreshock"] - f["template"] for f in fresh])),
                         "earlier_ci": fault_interval(fresh, "template")},
            "by_minutes": [slice_faults("minutes", m) for m in MINUTES],
            "by_fault": [slice_faults("fault", f) for f in FAULTS],
            "by_server": {s: float(np.median([f["foreshock"] for f in faults if f["server"] == s]))
                          for s in HELD_OUT if any(f["server"] == s for f in faults)},
        },
        "blame": {"incidents": len(blame), "top1": float(np.mean([b["top1"] for b in blame])),
                  "top3": float(np.mean([b["top3"] for b in blame])), "chance": float(np.mean([b["chance"] for b in blame]))},
    }


def fault_interval(faults: list[dict], baseline: str) -> list[float]:
    by = {}
    for f in faults:
        by.setdefault(f["server"], []).append(f["foreshock"] - f[baseline])
    return interval(list(by.values()), lambda runs: np.median(np.concatenate(runs)))
