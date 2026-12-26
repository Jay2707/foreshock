// Train on the first part of any table of numbers, then flag what stops looking like it.
// The same recipe as detector.py with windows scaled to short files: isolation forest + denoising autoencoder on drift-aware features.

const TREES = 100, SAMPLE = 256, TOP = 6, REFRESH = 60, EPOCHS = 25;
const MAX_ROWS = 20000, MAX_COLUMNS = 60, MIN_ROWS = 200;

function random(seed) { // mulberry32, so a file always gives the same answer
  return () => {
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function quantile(sorted, q) {
  const at = q * (sorted.length - 1), lo = Math.floor(at);
  return sorted[lo] + (sorted[Math.min(lo + 1, sorted.length - 1)] - sorted[lo]) * (at - lo);
}

function split(line, sep) {
  if (!line.includes('"')) return line.split(sep);
  const out = [""];
  let quoted = false;
  for (let i = 0; i < line.length; i++) {
    const ch = line[i];
    if (ch === '"') {
      if (quoted && line[i + 1] === '"') out[out.length - 1] += line[++i];
      else quoted = !quoted;
    } else if (ch === sep && !quoted) out.push("");
    else out[out.length - 1] += ch;
  }
  return out;
}

const NUMBER = /^[-+]?(\d+\.?\d*|\.\d+)(e[-+]?\d+)?%?$/i;

// Returns the numeric columns, the row labels, and what was left out. Throws an Error a person can act on.
export function parseTable(text) {
  const lines = text.replace(/^\uFEFF/, "").split(/\r?\n/).filter((l) => l.trim());
  if (lines.length < 2) throw new Error("That file is empty.");
  const sep = [",", "\t", ";", "|"].sort((a, b) => lines[0].split(b).length - lines[0].split(a).length)[0];
  const head = split(lines[0], sep).map((c) => c.trim());
  const headless = head.every((c) => c === "" || NUMBER.test(c));
  let rows = (headless ? lines : lines.slice(1)).map((l) => split(l, sep).map((c) => c.trim()));
  if (rows.length < MIN_ROWS) throw new Error(`It needs at least ${MIN_ROWS} rows to learn what normal looks like. This file has ${rows.length}.`);
  const notes = [];
  if (rows.length > MAX_ROWS) {
    notes.push(`Only the last ${MAX_ROWS.toLocaleString("en")} of ${rows.length.toLocaleString("en")} rows were used.`);
    rows = rows.slice(-MAX_ROWS);
  }
  let labels = null;
  const names = [], columns = [], dropped = [];
  head.forEach((name, c) => {
    const title = headless || !name ? `Column ${c + 1}` : name;
    const values = rows.map((r) => (NUMBER.test(r[c] ?? "") ? parseFloat(r[c]) : NaN));
    const good = values.filter((v) => !Number.isNaN(v)).length;
    const filled = rows.filter((r) => r[c]).length;
    const counts = c === 0 && values.every((v, i) => !i || v > values[i - 1]); // a clock or a row number, not a metric
    if (counts || (filled && good < filled * 0.5)) {
      if (!labels && (counts || !Number.isNaN(Date.parse(rows[0][c])) || (c === 0 && new Set(rows.map((r) => r[0])).size === rows.length))) labels = rows.map((r) => r[c]);
      else dropped.push(title);
      return;
    }
    let last = values.find((v) => !Number.isNaN(v));
    for (let i = 0; i < values.length; i++) Number.isNaN(values[i]) ? (values[i] = last) : (last = values[i]);
    if (last === undefined || values.every((v) => v === values[0])) return dropped.push(title);
    names.push(title);
    columns.push(values);
  });
  if (!names.length) throw new Error("No column of changing numbers was found.");
  if (names.length > MAX_COLUMNS) notes.push(`Only the first ${MAX_COLUMNS} of ${names.length} columns were used.`);
  if (dropped.length) notes.push(`Skipped ${dropped.slice(0, 4).join(", ")}${dropped.length > 4 ? ` and ${dropped.length - 4} more` : ""}: text, or never changes.`);
  names.length = columns.length = Math.min(names.length, MAX_COLUMNS);
  const m = names.length, n = rows.length, x = new Float64Array(n * m);
  columns.forEach((col, j) => col.forEach((v, t) => (x[t * m + j] = v)));
  return { names, n, m, x, labels: labels ?? rows.map((_, i) => `Row ${i + 1}`), notes };
}

function makeFeatures({ x, n, m }, train) {
  const mean = new Float64Array(m), std = new Float64Array(m), f = new Float32Array(n * 2 * m);
  for (let j = 0; j < m; j++) {
    let sq = 0, lo = Infinity, hi = -Infinity;
    for (let t = 0; t < train; t++) {
      const v = x[t * m + j];
      mean[j] += v / train;
      lo = Math.min(lo, v);
      hi = Math.max(hi, v);
    }
    for (let t = 0; t < train; t++) sq += (x[t * m + j] - mean[j]) ** 2 / train;
    std[j] = Math.max(Math.sqrt(sq), (hi - lo) * 0.01, Math.abs(mean[j]) * 1e-3, 1e-9);
    const spans = [5, Math.max(30, train / 12), Math.max(60, train)].map((s) => 2 / (s + 1));
    let [fast, mid, slow] = [0, 0, 0];
    for (let t = 0; t < n; t++) {
      const z = Math.max(-8, Math.min(8, (x[t * m + j] - mean[j]) / std[j]));
      if (t === 0) fast = mid = z;
      fast += spans[0] * (z - fast);
      mid += spans[1] * (z - mid);
      slow += spans[2] * (z - slow);
      f[t * 2 * m + j] = fast - slow;
      f[t * 2 * m + m + j] = fast - mid;
    }
  }
  return f;
}

const pathLength = (n) => (n <= 1 ? 0 : n === 2 ? 1 : 2 * (Math.log(n - 1) + 0.5772156649) - (2 * (n - 1)) / n);

export function growForest(f, d, train, rand) {
  const size = Math.min(SAMPLE, train), limit = Math.ceil(Math.log2(size));
  const grow = (rows, depth) => {
    if (depth < limit && rows.length > 1) for (let tries = 0; tries < 8; tries++) {
      const j = Math.floor(rand() * d);
      let lo = Infinity, hi = -Infinity;
      for (const r of rows) {
        lo = Math.min(lo, f[r * d + j]);
        hi = Math.max(hi, f[r * d + j]);
      }
      if (hi <= lo) continue;
      const cut = lo + rand() * (hi - lo), left = rows.filter((r) => f[r * d + j] <= cut), right = rows.filter((r) => f[r * d + j] > cut);
      if (left.length && right.length) return { j, cut, left: grow(left, depth + 1), right: grow(right, depth + 1) };
    }
    return { depth: depth + pathLength(rows.length) };
  };
  const trees = Array.from({ length: TREES }, () => {
    const pick = new Set();
    while (pick.size < size) pick.add(Math.floor(rand() * train));
    return grow([...pick], 0);
  });
  return (t) => {
    let sum = 0;
    for (let node of trees) {
      while (node.left) node = f[t * d + node.j] <= node.cut ? node.left : node.right;
      sum += node.depth;
    }
    return 2 ** (-sum / TREES / pathLength(size));
  };
}

// Denoising autoencoder trained with Adam, by hand: five layers of tanh around a narrow middle
export async function trainAutoencoder(f, d, train, rand, onEpoch) {
  const wide = Math.max(6, Math.min(48, Math.round(d * 0.63))), narrow = Math.max(2, Math.min(12, Math.round(d * 0.16)));
  const sizes = [d, wide, narrow, wide, d];
  const layers = sizes.slice(1).map((out, l) => {
    const from = sizes[l], size = (from + 1) * out, reach = 1 / Math.sqrt(from); // last column is the bias
    return { from, out, w: Float64Array.from({ length: size }, () => (rand() * 2 - 1) * reach), g: new Float64Array(size), a: new Float64Array(size), b: new Float64Array(size) };
  });
  const values = sizes.map((s) => new Float64Array(s)), errors = sizes.map((s) => new Float64Array(s));
  const forward = () => layers.forEach(({ from, out, w }, l) => {
    const h = values[l], y = values[l + 1];
    for (let o = 0; o < out; o++) {
      const at = o * (from + 1);
      let sum = w[at + from];
      for (let i = 0; i < from; i++) sum += w[at + i] * h[i];
      y[o] = l < layers.length - 1 ? Math.tanh(sum) : sum;
    }
  });
  const noise = () => Math.sqrt(-2 * Math.log(1 - rand())) * Math.cos(6.283185 * rand()) * 0.1;
  const order = Array.from({ length: train }, (_, i) => i), batch = train < 1500 ? 32 : 128, epochs = EPOCHS;
  let step = 0;
  for (let epoch = 0; epoch < epochs; epoch++) {
    for (let i = train - 1; i > 0; i--) {
      const k = Math.floor(rand() * (i + 1));
      [order[i], order[k]] = [order[k], order[i]];
    }
    let loss = 0;
    for (let start = 0; start < train; start += batch) {
      const rows = order.slice(start, start + batch);
      layers.forEach((l) => l.g.fill(0));
      for (const r of rows) {
        for (let i = 0; i < d; i++) values[0][i] = f[r * d + i] + noise();
        forward();
        const last = errors.at(-1);
        for (let i = 0; i < d; i++) {
          const miss = values.at(-1)[i] - f[r * d + i];
          loss += (miss * miss) / d / train;
          last[i] = (2 * miss) / d / rows.length;
        }
        for (let l = layers.length - 1; l >= 0; l--) {
          const { from, out, w, g } = layers[l], h = values[l], y = values[l + 1], e = errors[l + 1], back = errors[l].fill(0);
          for (let o = 0; o < out; o++) {
            const slope = e[o] * (l < layers.length - 1 ? 1 - y[o] * y[o] : 1), at = o * (from + 1);
            for (let i = 0; i < from; i++) {
              back[i] += w[at + i] * slope;
              g[at + i] += slope * h[i];
            }
            g[at + from] += slope;
          }
        }
      }
      step++;
      const c1 = 1 - 0.9 ** step, c2 = 1 - 0.999 ** step;
      for (const { w, g, a, b } of layers) for (let i = 0; i < w.length; i++) {
        a[i] = 0.9 * a[i] + 0.1 * g[i];
        b[i] = 0.999 * b[i] + 0.001 * g[i] * g[i];
        w[i] -= (0.004 * (a[i] / c1)) / (Math.sqrt(b[i] / c2) + 1e-8);
      }
    }
    await onEpoch?.((epoch + 1) / epochs, loss);
  }
  return (t, into) => {
    for (let i = 0; i < d; i++) values[0][i] = f[t * d + i];
    forward();
    for (let i = 0; i < d; i++) into[i] = Math.abs(values.at(-1)[i] - f[t * d + i]);
  };
}

// share: how much of the file, from the start, to treat as normal. Scores: 0 is typical, 1 is the worst 1% of normal.
export async function detect(table, share = 0.5, onProgress) {
  const { n, m, names } = table, train = Math.floor(n * share), d = 2 * m, cut = Math.floor(train * 0.7), rand = random(7);
  const f = makeFeatures(table, cut);
  const isolation = growForest(f, d, cut, rand);
  const miss = await trainAutoencoder(f, d, cut, rand, onProgress);
  const residual = new Float32Array(n * d), one = new Float64Array(d);
  for (let t = 0; t < n; t++) {
    miss(t, one);
    residual.set(one, t * d);
  }
  const scale = Array.from({ length: d }, (_, i) => {
    const held = [];
    for (let t = cut; t < train; t++) held.push(residual[t * d + i]);
    return quantile(held.sort((a, b) => a - b), 0.99) + 0.1;
  });
  const raw = [new Float64Array(n), new Float64Array(n)], blame = new Float32Array(n * m), top = Math.min(TOP, d);
  for (let t = 0; t < n; t++) {
    for (let i = 0; i < d; i++) one[i] = residual[t * d + i] / scale[i];
    for (let j = 0; j < m; j++) blame[t * m + j] = Math.max(one[j], one[m + j]);
    raw[0][t] = isolation(t);
    raw[1][t] = Float64Array.from(one).sort().subarray(-top).reduce((a, b) => a + b) / top;
  }
  const score = new Float32Array(n);
  raw.forEach((r) => {
    const held = r.slice(cut, train).sort(), floor = 0.5 * (quantile(held, 0.99) - quantile(held, 0.5)) + 1e-6;
    let mid, spread;
    for (let t = 0; t < n; t++) {
      if (t === 0 || (t >= train && (t - train) % REFRESH === 0)) { // trailing window, so slow drift is forgiven
        const past = r.slice(Math.max(0, t - train), Math.max(t, train)).sort();
        mid = quantile(past, 0.5);
        spread = Math.max(quantile(past, 0.99) - mid, floor);
      }
      score[t] += (r[t] - mid) / spread / 2;
    }
  });
  return { ...table, names, train, score, blame };
}

// Runs above the limit, joined across short gaps, each with the columns that explain it
export function findings({ score, blame, names, labels, m, n, train }, limit) {
  const gap = 10, out = [];
  for (let t = train; t < n; t++) if (score[t] > limit) {
    const open = out.at(-1);
    if (open && t - open.end <= gap) open.end = t + 1;
    else out.push({ start: t, end: t + 1, peak: 0 });
    out.at(-1).peak = Math.max(out.at(-1).peak, score[t]);
  }
  return out.map((e) => {
    const sum = new Float64Array(m);
    for (let t = e.start; t < Math.min(e.end, e.start + 30); t++) for (let j = 0; j < m; j++) sum[j] += blame[t * m + j];
    const order = [...sum.keys()].sort((a, b) => sum[b] - sum[a]).slice(0, 3);
    return { ...e, from: labels[e.start], to: labels[e.end - 1], columns: order, why: order.map((j) => names[j]) };
  });
}
