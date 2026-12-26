// The Foreshock detector in plain JavaScript. Loads what export.py packed and reproduces detector.py
// minute by minute; tests/test_engine.py holds the two to the same scores.

const TYPES = { f4: Float32Array, f8: Float64Array, i1: Int8Array, u1: Uint8Array, u2: Uint16Array };
export function unpack(text, type) {
  const bytes = Uint8Array.from(atob(text), (c) => c.charCodeAt(0));
  return new TYPES[type](bytes.buffer);
}

export const FAULTS = {
  "Memory leak": { mem_u_e: [1, "line"], mem_u: [1, "line"], disk_r: [0.4, "late"], cpu_r: [0.2, "late"] },
  "Disk stall": { disk_u: [1, "line"], disk_svc: [0.8, "curve"], disk_wa: [0.8, "curve"], disk_q: [0.6, "late"], load_1: [0.5, "curve"] },
  "Connection leak": { tcp_use: [1, "line"], curr_estab: [1, "line"], tcp_tw: [0.5, "curve"] },
  "Retry storm": { retransegs: [1, "storm"], tcp_timeouts: [0.9, "storm"], out_rsts: [0.7, "storm"], active_opens: [0.5, "storm"], out_segs: [0.4, "storm"] },
  "Runaway CPU": { cpu_r: [1, "line"], load_1: [0.9, "line"], load_5: [0.7, "curve"], load_15: [0.5, "curve"] },
};
const SHAPES = {
  line: (p) => p,
  curve: (p) => p ** 2,
  late: (p) => p ** 4,
  storm: (p) => Math.expm1(4 * p) / Math.expm1(4),
};
const GOLDEN = ["cpu_r", "load_1", "mem_u_e", "disk_u", "eth1_fi", "eth1_fo"];
const HOLD = 5, WINDOW = 3 * 1440, REFRESH = 60, TOP = 6;

export function prepare(d) {
  return {
    ...d,
    x: unpack(d.x, "f4"), before: unpack(d.before, "f4"), mean: unpack(d.mean, "f8"), std: unpack(d.std, "f8"),
    ewma: unpack(d.ewma, "f8"), scores: unpack(d.scores, "f8"),
    ruleBase: unpack(d.ruleBase, "f8"), ruleStd: unpack(d.ruleStd, "f8"), residualScale: unpack(d.residualScale, "f8"),
    forest: { ...d.forest, feature: unpack(d.forest.feature, "i1"), value: unpack(d.forest.value, "f4"), right: unpack(d.forest.right, "u2") },
    net: d.net.map((l) => ({ w: unpack(l.w, "f4"), b: unpack(l.b, "f4"), rows: l.shape[0], cols: l.shape[1] })),
  };
}

function isolation({ feature, value, right, roots, norm }, f) {
  let depth = 0;
  for (const root of roots) {
    let i = root;
    while (feature[i] >= 0) i = f[feature[i]] <= value[i] ? i + 1 : root + right[i];
    depth += value[i];
  }
  return 2 ** (-depth / norm);
}

function reconstruct(net, f) {
  let h = f;
  net.forEach(({ w, b, rows, cols }, layer) => {
    const out = new Float64Array(rows);
    for (let r = 0; r < rows; r++) {
      let sum = b[r];
      for (let c = 0; c < cols; c++) sum += w[r * cols + c] * h[c];
      out[r] = layer < net.length - 1 ? Math.tanh(sum) : sum;
    }
    h = out;
  });
  return h;
}

function quantiles(values, qs) {
  const s = Float64Array.from(values).sort();
  return qs.map((q) => {
    const at = q * (s.length - 1), lo = Math.floor(at);
    return s[lo] + (s[Math.min(lo + 1, s.length - 1)] - s[lo]) * (at - lo);
  });
}

// Play `lab` forward, breaking it with `fault` so that it fails `minutes` after onset. fault = null leaves it healthy.
// fixAt is the minute someone repairs it: the fault stops growing and drains away over the next half hour.
export function simulate(lab, fault, minutes, fixAt = Infinity) {
  const m = lab.metrics.length, total = lab.leadIn + minutes;
  const plan = Object.entries(FAULTS[fault] ?? {}).map(([name, [share, shape]]) => [lab.metrics.indexOf(name), share, SHAPES[shape]]);
  const golden = GOLDEN.map((g) => lab.metrics.indexOf(g));
  const state = Float64Array.from(lab.ewma), alpha = lab.spans.map((s) => 2 / (s + 1));
  const iso = [], rec = [];
  for (let i = 0; i < lab.scores.length; i += 2) { iso.push(lab.scores[i]); rec.push(lab.scores[i + 1]); }
  const first = lab.minute - iso.length; // absolute minute of iso[0]
  const x = new Float32Array(total * m), blame = new Float32Array(total * m), fused = new Float32Array(total);
  const recent = [];
  for (let i = 0; i < lab.before.length; i += m) recent.push(lab.before.subarray(i, i + m));
  const out = { x, blame, fused, total, onset: lab.leadIn, fails: total, foreshock: null, rule: null, template: null, templateWasOn: false };
  const f = new Float32Array(2 * m), residual = new Float64Array(2 * m);
  let mid, spread;

  for (let t = 0; t < total; t++) {
    const row = x.subarray(t * m, t * m + m), since = t - lab.leadIn;
    row.set(lab.x.subarray(t * m, t * m + m));
    if (since >= 0) {
      const p = Math.min((Math.min(t, fixAt) - lab.leadIn + 1) / minutes, 1), left = t > fixAt ? Math.exp((fixAt - t) / 7) : 1;
      for (const [j, share, shape] of plan) row[j] += left * share * shape(p) * (1 - row[j]);
    }

    for (let j = 0; j < m; j++) {
      const z = Math.max(-8, Math.min(8, (row[j] - lab.mean[j]) / lab.std[j]));
      for (let e = 0; e < 3; e++) state[e * m + j] += alpha[e] * (z - state[e * m + j]);
      f[j] = state[j] - state[2 * m + j];
      f[m + j] = state[j] - state[m + j];
    }
    const guess = reconstruct(lab.net, f);
    for (let j = 0; j < 2 * m; j++) residual[j] = Math.abs(guess[j] - f[j]) / lab.residualScale[j];
    for (let j = 0; j < m; j++) blame[t * m + j] = Math.max(residual[j], residual[m + j]);

    const now = lab.minute + t;
    if (t === 0 || now % REFRESH === 0) {
      const end = now - (now % REFRESH) - first;
      [mid, spread] = [[], []];
      [iso, rec].forEach((s, c) => {
        const [a, b] = quantiles(s.slice(end - WINDOW, end), [0.5, 0.99]);
        mid.push(a);
        spread.push(Math.max(b - a, lab.floor[c]));
      });
    }
    iso.push(isolation(lab.forest, f));
    rec.push(Float64Array.from(residual).sort().subarray(-TOP).reduce((a, b) => a + b) / TOP);
    fused[t] = ((iso.at(-1) - mid[0]) / spread[0] + (rec.at(-1) - mid[1]) / spread[1]) / 2;

    recent.push(row);
    if (recent.length > HOLD) recent.shift();
    const held = (j, limit) => recent.every((r) => r[j] > limit);
    const ruleOn = row.some((_, j) => held(j, lab.ruleBase[j] + lab.kRule * lab.ruleStd[j]));
    const templateOn = golden.some((j) => held(j, 0.9));
    if (since < 0) out.templateWasOn = templateOn;
    else {
      if (out.foreshock === null && fused[t] > lab.k) out.foreshock = t;
      if (out.rule === null && ruleOn) out.rule = t;
      if (out.template === null && templateOn) out.template = t;
    }
  }
  return out;
}
