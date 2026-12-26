// The live half: the same two kinds of model, trained in seconds on whatever machine opened the page
import { growForest, trainAutoencoder } from "./detect.js";

const quantile = (s, q) => s[Math.min(s.length - 1, Math.floor(q * s.length))];

// rows: calm readings, one array per sample. Returns score(row): 1 or more means unlike anything heard while calm.
export async function learn(rows) {
  const m = rows[0].length, d = 2 * m, copies = Math.ceil(900 / rows.length);
  const mean = Array.from({ length: m }, (_, j) => rows.reduce((a, r) => a + r[j], 0) / rows.length);
  const std = mean.map((u, j) => Math.max(Math.sqrt(rows.reduce((a, r) => a + (r[j] - u) ** 2, 0) / rows.length), Math.abs(u) * 0.15, 0.15));
  const features = () => {
    const slow = new Float64Array(m);
    return (row) => { // the reading now, and its short average
      const f = new Float32Array(d);
      for (let j = 0; j < m; j++) {
        const z = Math.max(-40, Math.min(40, (row[j] - mean[j]) / std[j]));
        slow[j] += (z - slow[j]) / 4;
        f[j] = z;
        f[m + j] = slow[j];
      }
      return f;
    };
  };
  const extract = features(), calm = rows.map(extract), f = new Float32Array(rows.length * copies * d + d), random = () => Math.random();
  for (let c = 0; c < copies; c++) calm.forEach((r, i) => f.set(r, (c * rows.length + i) * d));
  const n = rows.length * copies, probe = f.subarray(n * d), miss = await trainAutoencoder(f, d, n, random), isolation = growForest(f, d, n, random), one = new Float64Array(d);
  const measure = (r) => { // the last slot of f is the reading being judged
    probe.set(r);
    miss(n, one);
    return [isolation(n), Float64Array.from(one).sort().subarray(-3).reduce((a, b) => a + b) / 3, Float64Array.from({ length: m }, (_, j) => Math.max(one[j], one[m + j]))];
  };
  const heard = calm.map(measure), scale = [0, 1].map((k) => {
    const s = heard.map((h) => h[k]).sort((a, b) => a - b), mid = quantile(s, 0.5);
    return [mid, Math.max(quantile(s, 0.95) - mid, k ? 0.3 : 0.05)];
  });
  const judge = (r) => {
    const h = measure(r), [a, b] = scale.map(([mid, reach], k) => (h[k] - mid) / reach);
    return { score: (a + b) / 2 / 1.5, blame: h[2] }; // half as far again as calm usually strays. Not the single oddest moment: one hiccup would leave it deaf
  };
  return (row) => judge(extract(row));
}

export const HOLD = 3; // readings in a row before it speaks, so one hiccup is not an alarm
