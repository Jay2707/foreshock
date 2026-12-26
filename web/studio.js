// Your data: drop a table in, watch the models train on it, read what they found. Nothing leaves the browser.
import { detect, findings, parseTable } from "./detect.js";
import { DIM, EARLY, FONT, GROUND, PALE, $, el, paper, severity, still } from "./ui.js";

export function studio() {
  let table = null, result = null, found = [], chosen = 0, share = 0.5, run = 0, losses = [], hover = null, title = "";
  const canvas = $("scan");

  const say = (state) => ($("studio").dataset.state = state);
  function fail(message) {
    say("error");
    $("studio-error").textContent = message;
  }

  async function load(text, name) {
    title = name;
    try {
      table = parseTable(text);
    } catch (e) {
      return fail(e.message);
    }
    await train();
  }

  async function train() {
    if (!table) return;
    const mine = ++run;
    losses = [];
    say("training");
    $("file-name").textContent = title;
    $("file-note").textContent = [`${table.n.toLocaleString("en")} rows, ${table.m} metrics.`, ...table.notes].join(" ");
    let painted = 0;
    const answer = await detect(table, share, async (done, loss) => {
      if (mine !== run) throw new Error("stopped");
      losses.push(loss);
      if (performance.now() - painted < 30 && done < 1) return;
      $("train-bar").style.width = `${done * 100}%`;
      $("train-note").textContent = done < 1 ? `Learning what normal looks like, ${Math.round(done * 100)}%` : "Scoring every row";
      learning();
      await new Promise((r) => setTimeout(r)); // let the page breathe between epochs
      painted = performance.now();
    }).catch((e) => {
      if (e.message !== "stopped") {
        console.error(e);
        fail("The models could not train on that file. Try fewer columns, or a longer normal period.");
      }
      return null;
    });
    if (!answer || mine !== run) return;
    result = answer;
    chosen = 0;
    say("done");
    show();
    if (!still.matches) canvas.animate([{ clipPath: "inset(0 100% 0 0)" }, { clipPath: "inset(0 0 0 0)" }], { duration: 900, easing: "ease-out" });
  }

  function learning() {
    const p = paper($("loss"));
    if (!p) return;
    const { c, W, H } = p, top = Math.max(...losses);
    c.strokeStyle = EARLY;
    c.lineWidth = 3;
    c.beginPath();
    losses.forEach((v, i) => c.lineTo(8 + (i / 24) * (W - 16), H - 8 - (v / top) * (H - 20)));
    c.stroke();
  }

  function show() {
    if (!result) return;
    const limit = Number($("limit").value);
    found = findings(result, limit);
    chosen = Math.min(chosen, Math.max(0, found.length - 1));
    const scored = result.n - result.train;
    $("found-title").textContent = found.length ? `${found.length} unusual stretch${found.length > 1 ? "es" : ""} found` : "Nothing unusual found";
    $("found-note").textContent = found.length ? `In the ${scored.toLocaleString("en")} rows after the normal period.` : "Raise the sensitivity to look for smaller changes.";
    const worst = [...found.keys()].sort((a, b) => found[b].peak - found[a].peak).slice(0, 30).sort((a, b) => a - b);
    $("found").replaceChildren(...worst.map((i) => {
      const f = found[i];
      return el("li", { className: i === chosen ? "on" : "" }, el("button", { type: "button", ariaPressed: String(i === chosen), onclick() { chosen = i; show(); } },
        el("i", { style: `background:${severity(f.peak / limit)}` }),
        el("span", {}, el("b", { textContent: f.why[0] }), el("small", { textContent: `${f.from}${f.end - f.start > 1 ? ` to ${f.to}` : ""}` })),
        el("em", { textContent: `${f.peak.toFixed(1)}×` })));
    }));
    $("copy-found").disabled = !found.length;
    draw();
  }

  // Score, then a heat row per metric, then the chosen stretch's own readings
  function draw() {
    const p = paper(canvas);
    if (!p || !result) return;
    const { c, W, H } = p, { n, m, score, blame, names, x, train } = result, limit = Number($("limit").value), pick = found[chosen];
    const left = W < 560 ? 92 : 148, right = 14, X = (t) => left + (t / n) * (W - left - right), columns = Math.floor((W - left - right) / 3);
    const text = (s, px, py, color, align = "left", weight = 500) => {
      c.font = `${weight} 13px ${FONT}`;
      c.fillStyle = color;
      c.textAlign = align;
      c.fillText(s, px, py);
    };
    const clip = (s) => { // long column names must not run into the chart
      c.font = `500 13px ${FONT}`;
      if (c.measureText(s).width <= left - 22) return s;
      while (s.length > 1 && c.measureText(`${s}…`).width > left - 22) s = s.slice(0, -1);
      return `${s}…`;
    };
    c.fillStyle = "#ffffff0e";
    c.fillRect(X(0), 0, X(train) - X(0), H);
    text(W < 560 ? "Normal" : "Learned as normal", X(0) + 8, 14, DIM);
    const base = 116, Y = (v) => base - 84 * Math.min(1, Math.log1p(Math.max(0, v)) / Math.log1p(25));
    text(W < 560 ? "Score" : "Anomaly score", left - 10, base - 40, PALE, "right", 600);
    for (let q = 0; q < columns; q++) {
      const from = Math.floor((q / columns) * n), to = Math.max(from + 1, Math.floor(((q + 1) / columns) * n));
      let v = 0;
      for (let t = from; t < to; t++) v = Math.max(v, score[t]);
      c.fillStyle = v > limit ? severity(v / limit) : "#eceae24d";
      c.fillRect(left + q * 3, Y(v), 2.2, base - Y(v) + 1);
    }
    c.strokeStyle = PALE;
    c.setLineDash([3, 4]);
    c.beginPath();
    c.moveTo(left, Y(limit));
    c.lineTo(W - right, Y(limit));
    c.stroke();
    c.setLineDash([]);

    const total = new Float64Array(m);
    found.forEach((f) => { for (let t = f.start; t < f.end; t++) for (let j = 0; j < m; j++) total[j] += Math.min(20, blame[t * m + j]); });
    const rows = [...total.keys()].sort((a, b) => (pick ? pick.columns.includes(b) - pick.columns.includes(a) : 0) || total[b] - total[a]).slice(0, 10);
    const rowH = 20, heatTop = base + 26;
    rows.forEach((j, r) => {
      const y = heatTop + r * rowH;
      text(clip(names[j]), left - 10, y + rowH / 2, pick?.columns.includes(j) ? PALE : DIM, "right", pick?.columns.includes(j) ? 650 : 500);
      for (let q = 0; q < columns; q++) {
        const from = Math.floor((q / columns) * n), to = Math.max(from + 1, Math.floor(((q + 1) / columns) * n));
        let v = 0;
        for (let t = from; t < to; t++) v = Math.max(v, blame[t * m + j]);
        c.fillStyle = v > 1.5 ? severity(v / 1.5) : "#ffffff0d";
        c.fillRect(left + q * 3, y + 2, 2.6, rowH - 4);
      }
    });

    const lineTop = heatTop + rows.length * rowH + 26, lineH = Math.max(40, (H - lineTop - 10) / 3 - 10);
    if (pick) pick.columns.forEach((j, r) => {
      const y = lineTop + r * (lineH + 10);
      let lo = Infinity, hi = -Infinity;
      for (let t = 0; t < n; t++) {
        lo = Math.min(lo, x[t * m + j]);
        hi = Math.max(hi, x[t * m + j]);
      }
      const V = (v) => y + lineH - ((v - lo) / (hi - lo || 1)) * lineH;
      text(clip(names[j]), left - 10, y + lineH / 2, PALE, "right", 600);
      c.lineWidth = 1.4;
      for (const [from, to, color] of [[0, n, "#eceae28c"], [Math.max(0, pick.start - 1), pick.end, "#ff6a35"]]) {
        c.strokeStyle = color;
        c.beginPath();
        for (let t = from; t < to; t++) c.lineTo(X(t), V(x[t * m + j]));
        c.stroke();
        c.lineWidth = 2.4;
      }
    });
    if (pick) {
      c.strokeStyle = PALE;
      c.lineWidth = 1.5;
      c.beginPath();
      c.roundRect(X(pick.start) - 3, 24, Math.max(6, X(pick.end) - X(pick.start) + 6), H - 30, 4);
      c.stroke();
    }
    if (hover && hover.x > left && hover.x < W - right) {
      const t = Math.min(n - 1, Math.floor(((hover.x - left) / (W - left - right)) * n)), r = Math.floor((hover.y - heatTop) / rowH), j = rows[r];
      const s = j === undefined ? `${result.labels[t]}: score ${Math.max(0, score[t]).toFixed(1)}` : `${result.labels[t]}: ${names[j]} ${Number(x[t * m + j].toPrecision(4))}`;
      c.font = `600 13px ${FONT}`;
      const w = c.measureText(s).width + 20, px = Math.min(Math.max(4, hover.x - w / 2), W - w - 4), py = Math.max(4, hover.y - 38);
      c.fillStyle = PALE;
      c.beginPath();
      c.roundRect(px, py, w, 26, 6);
      c.fill();
      c.fillRect(hover.x, 24, 1, H - 30);
      text(s, px + 10, py + 13, GROUND, "left", 600);
    }
  }
  canvas.onpointermove = (e) => {
    hover = { x: e.offsetX, y: e.offsetY };
    draw();
  };
  canvas.onpointerleave = () => {
    hover = null;
    draw();
  };
  canvas.onclick = (e) => {
    if (!result) return;
    const W = canvas.clientWidth, left = W < 560 ? 92 : 148, t = ((e.offsetX - left) / (W - left - 14)) * result.n;
    if (!found.length || t < 0) return;
    chosen = found.map((f, i) => [Math.max(f.start - t, t - f.end), i]).sort((a, b) => a[0] - b[0])[0][1];
    show();
  };

  async function open(file) {
    if (!file) return;
    if (file.size > 30e6) return fail("That file is over 30 MB. Try a shorter time range.");
    await load(await file.text(), file.name);
  }
  $("file").onchange = (e) => {
    open(e.target.files[0]);
    e.target.value = "";
  };
  const drop = $("drop");
  for (const name of ["dragover", "dragleave", "drop"]) $("studio").addEventListener(name, (e) => {
    e.preventDefault();
    drop.classList.toggle("over", name === "dragover");
    if (name === "drop") open(e.dataTransfer.files[0]);
  });
  $("paste-go").onclick = () => load($("paste").value, "Pasted table");
  const sample = async () => {
    try {
      const r = await fetch("data/sample.csv");
      if (!r.ok) throw new Error(r.status);
      await load(await r.text(), "Example: 40 hours of a real server");
    } catch (e) {
      console.error(e);
      fail("The example did not load. You can still use your own file.");
    }
  };
  $("sample").onclick = sample;
  $("limit").oninput = show;
  $("share").oninput = (e) => ($("share-note").textContent = `First ${e.target.value}% of the file`);
  $("share").onchange = (e) => {
    share = e.target.value / 100;
    train();
  };
  $("copy-found").onclick = async () => {
    const quote = (v) => `"${String(v).replace(/^[=+\-@]/, "'$&").replaceAll('"', '""')}"`; // a cell must not run as a formula
    const csv = ["from,to,score,first_suspect,second_suspect,third_suspect", ...found.map((f) => [f.from, f.to, f.peak.toFixed(2), ...f.why].map(quote).join())].join("\n");
    try {
      await navigator.clipboard.writeText(csv);
      $("copy-found").textContent = "Copied as CSV";
    } catch {
      $("copy-found").textContent = "Copying is blocked here";
    }
    setTimeout(() => ($("copy-found").textContent = "Copy findings"), 1800);
  };
  new ResizeObserver(draw).observe(canvas);
  sample();
  return { enter: draw };
}
