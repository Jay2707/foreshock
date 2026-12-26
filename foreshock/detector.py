"""Isolation Forest + autoencoder over drift-aware features, scored against each server's recent past.

Everything is causal: the score for a minute uses that minute and earlier ones only.
"""
from dataclasses import dataclass

import numpy as np
import torch
from scipy.signal import lfilter
from sklearn.ensemble import IsolationForest
from torch import nn

FAST, HOUR, DAY = 5, 120, 2880  # EWMA spans, minutes
TOP = 6  # an incident usually moves a handful of metrics, not all 38
WINDOW, REFRESH = 3 * 1440, 60  # score baseline: trailing three days, refreshed hourly


def ewma(x: np.ndarray, span: int) -> np.ndarray:
    a = 2 / (span + 1)
    return lfilter([a], [1, a - 1], x, axis=0, zi=(1 - a) * x[:1])[0]


def features(x: np.ndarray, mean: np.ndarray, std: np.ndarray, drift_aware: bool = True) -> np.ndarray:
    z = np.clip((x - mean) / std, -8, 8)
    fast = ewma(z, FAST)
    level = fast - ewma(z, DAY) if drift_aware else fast
    return np.concatenate([level, fast - ewma(z, HOUR)], axis=1).astype(np.float32)


@dataclass
class Detector:
    mean: np.ndarray
    std: np.ndarray
    forest: IsolationForest
    net: nn.Sequential
    residual_scale: np.ndarray
    floor: np.ndarray  # smallest score spread per model, so a quiet week cannot make it hypersensitive
    drift_aware: bool = True

    @classmethod
    def fit(cls, x: np.ndarray, drift_aware: bool = True, seed: int = 0) -> "Detector":
        """Fit on the first 70% of `x`; set residual scales on the rest. No labels involved."""
        cut = int(len(x) * 0.7)
        mean, std = x[:cut].mean(0), np.maximum(x[:cut].std(0), 0.01)
        f = features(x, mean, std, drift_aware)
        forest = IsolationForest(n_estimators=100, max_samples=256, random_state=seed).fit(f[:cut])
        det = cls(mean, std, forest, train_autoencoder(f[:cut], seed), np.ones(f.shape[1]), np.zeros(2), drift_aware)
        det.residual_scale = np.quantile(det.residuals(f[cut:]), 0.99, axis=0) + 0.1
        held = det.raw_scores(f[cut:])
        det.floor = 0.5 * (np.quantile(held, 0.99, axis=0) - np.median(held, axis=0)) + 1e-6
        return det

    def residuals(self, f: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            t = torch.from_numpy(f)
            return (self.net(t) - t).abs().numpy() / self.residual_scale

    def raw_scores(self, f: np.ndarray) -> np.ndarray:
        """(minutes, 2): isolation score and mean of the worst reconstruction errors."""
        worst = np.partition(self.residuals(f), -TOP, axis=1)[:, -TOP:]
        return np.stack([-self.forest.score_samples(f), worst.mean(1)], axis=1)

    def score(self, x: np.ndarray, adaptive: bool = True) -> np.ndarray:
        """Per-model scores where 0 is typical for the last three days and 1 is their 99th percentile."""
        return calibrate(self.raw_scores(features(x, self.mean, self.std, self.drift_aware)), self.floor, adaptive=adaptive)

    def blame(self, f: np.ndarray) -> np.ndarray:
        """(minutes, metrics): how badly the autoencoder failed to explain each metric."""
        r = self.residuals(f)
        m = r.shape[1] // 2
        return np.maximum(r[:, :m], r[:, m:])


def train_autoencoder(f: np.ndarray, seed: int, epochs: int = 20) -> nn.Sequential:
    torch.manual_seed(seed)
    d = f.shape[1]
    net = nn.Sequential(nn.Linear(d, 48), nn.Tanh(), nn.Linear(48, 12), nn.Tanh(),
                        nn.Linear(12, 48), nn.Tanh(), nn.Linear(48, d))
    opt = torch.optim.Adam(net.parameters(), lr=2e-3)
    data = torch.from_numpy(f)
    for _ in range(epochs):
        for batch in torch.randperm(len(data)).split(256):
            clean = data[batch]
            loss = ((net(clean + 0.1 * torch.randn_like(clean)) - clean) ** 2).mean()  # denoising
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval()


def calibrate(raw: np.ndarray, floor: np.ndarray, start: int = 0, adaptive: bool = True) -> np.ndarray:
    """Rescale raw[start:] by the median and 99th percentile of the trailing window at each refresh."""
    out = np.empty((len(raw) - start, raw.shape[1]))
    for b in range(start - start % REFRESH, len(raw), REFRESH):
        past = raw[max(0, b - WINDOW):b] if adaptive and b >= WINDOW else raw[:WINDOW]
        mid, high = np.quantile(past, [0.5, 0.99], axis=0)
        lo = max(b, start)
        out[lo - start:b + REFRESH - start] = (raw[lo:b + REFRESH] - mid) / np.maximum(high - mid, floor)
    return out
