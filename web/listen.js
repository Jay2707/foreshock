// Measures the visitor's own device five times a second, learns its calm, then really overloads it until it stutters
import { COLS } from "./scene.js";
import { HOLD, learn } from "./live.js";
import { $, el } from "./ui.js";

const CALM = 100, HISTORY = 120, RAMP = 26, PEAK = 130; // readings to learn from, readings shown, seconds to reach PEAK ms of extra work a frame
const JANK = 50, STUTTER = 100; // ms: a standard long-task alert, and when anyone can feel it
const METRICS = [["Slowest frame", "ms"], ["Frame jitter", "ms"], ["Work per frame", "ms"], ["Timer delay", "ms"], ["Speed test", "ms"], ["Worker reply", "ms"]];

export function listener(view) {
  let state = "idle", rows = [], marks = [], judge = null, active = false, epoch = 0;
  let paces = [], gaps = [], work = [], late = [], trips = [], lastFrame = 0, tick = 0, began = 0, strikes = { ours: 0, jank: 0, stutter: 0 }, hit = {}, usual = 0, skip = 0, sent = 0, timer = 0;
  const values = METRICS.map(([name]) => el("b", { textContent: "–" }));
  $("readings").append(...METRICS.map(([name], j) => el("li", {}, el("span", { textContent: name }), values[j])));

  const after = new MessageChannel();
  let started = 0;
  after.port1.onmessage = () => work.push(performance.now() - started);
  let worker = null;
  try {
    worker = new Worker(URL.createObjectURL(new Blob(["onmessage = () => postMessage(0)"])));
    worker.onmessage = () => trips.push(performance.now() - sent);
    worker.onerror = () => (worker = null);
  } catch { /* the reading stays at zero, and a constant is never blamed */ }

  const beat = () => {
    const due = performance.now() + 40;
    timer = setTimeout(() => {
      late.push(Math.max(0, performance.now() - due));
      if (active) beat();
    }, 40);
  };
  const max = (a) => (a.length ? Math.max(...a) : 0), mean = (a) => (a.length ? a.reduce((x, y) => x + y, 0) / a.length : 0);
  function speed() {
    const t = performance.now();
    let s = 0;
    for (let i = 0; i < 60000; i++) s += Math.sqrt(i ^ s);
    return performance.now() - t + (s === -1 ? 1 : 0);
  }

  function say(title, body, button, enabled = true) {
    $("live-title").textContent = title;
    $("live-body").textContent = body;
    $("live-go").textContent = button;
    $("live-go").hidden = !button;
    $("live-go").disabled = !enabled;
  }

  function finish(stopped) {
    state = "done";
    const at = (k) => (hit[k] === undefined ? null : (hit[k] - began) / 1000), ours = at("ours"), felt = at("stutter"), jank = at("jank"), end = felt ?? RAMP + 4;
    const row = (name, v, kind) => el("li", { className: kind }, el("span", { textContent: name }), el("i", { style: `width:${v === null ? 0 : Math.min(100, (v / end) * 100)}%` }), el("b", { textContent: v === null ? "never" : `${v.toFixed(1)} s` }));
    $("race").replaceChildren(row("Foreshock spoke", ours, "ours"), row("A 50 ms alert spoke", jank, ""), row("You could feel it", felt, ""));
    $("race").hidden = false;
    if (stopped) return say("Stopped. Your device is back to normal.", "You can run it again whenever you like.", "Start again");
    if (ours !== null && felt !== null) say(`It warned you ${(felt - ours).toFixed(1)} seconds before you could feel it.`, "That was your own processor, not a recording. The load is gone and everything is back to normal.", "Try again");
    else if (ours !== null) say("It noticed. Your device never even stuttered.", "You have a fast machine. The load is gone now.", "Try again");
    else say("It missed that one.", "That happens. Close other heavy tabs so it hears a cleaner calm, then try again.", "Try again");
  }

  async function train() {
    state = "training";
    say("Learning your normal…", "Two small models are training on the last 20 seconds.", "");
    const mine = ++epoch, answer = await learn(rows.slice(-CALM));
    if (mine !== epoch || state !== "training") return;
    judge = answer;
    usual = mean(paces); // a slow device already runs at its own pace
    rows.slice(-CALM).forEach((r) => judge(r));
    marks = rows.map(() => ({ score: 0, blame: [] }));
    state = "ready";
    skip = 2;
    say("It knows your normal. Now break it.", "This makes your processor do more and more useless work until the page stutters. It stops by itself.", "Overload my device");
  }

  function sample(now) {
    const m = mean(gaps), row = [max(gaps), Math.sqrt(mean(gaps.map((g) => (g - m) ** 2))), mean(work), max(late), speed(), worker ? max(trips) || rows.at(-1)?.[5] || 0 : 0];
    [gaps, work, late, trips] = [[], [], [], []];
    if (worker) {
      sent = performance.now();
      worker.postMessage(0);
    }
    if (state === "training" || skip-- > 0) return; // training itself shakes the page
    rows.push(row);
    paces.push(m);
    const verdict = judge ? judge(row) : { score: 0, blame: [] };
    marks.push(verdict);
    if (rows.length > HISTORY) {
      rows.shift();
      paces.shift();
      marks.shift();
    }
    row.forEach((v, j) => {
      values[j].textContent = `${v.toFixed(v < 10 ? 1 : 0)} ms`;
      values[j].parentNode.classList.toggle("hot", state === "burning" && verdict.blame[j] > 1.6 && verdict.score > 0.7);
    });
    if (state === "listening") {
      const left = CALM - rows.length;
      if (left > 0) say(`Listening. ${Math.ceil(left / 5)} seconds.`, "Leave the page alone for a moment so it hears you calm.", "");
      else train();
    }
    if (state === "burning") {
      const test = { ours: verdict.score > 1, jank: row[0] > JANK, stutter: m > Math.max(STUTTER, usual * 2) };
      for (const k in test) {
        strikes[k] = test[k] ? strikes[k] + 1 : 0;
        if (strikes[k] < HOLD || hit[k] !== undefined) continue;
        hit[k] = now;
        if (k !== "ours") continue;
        const who = verdict.blame.indexOf(Math.max(...verdict.blame));
        view.shock(0.93, who, 0.9);
        say(`Foreshock heard it after ${((now - began) / 1000).toFixed(1)} seconds.`, `${METRICS[who][0]} moved first. The page still feels smooth, doesn't it? Wait.`, "Stop");
      }
      if (hit.stutter !== undefined || now - began > (RAMP + 4) * 1000) {
        view.shock(0.93, 2, 2);
        finish();
      }
    }
    paint();
  }

  function paint() {
    const out = new Float32Array(COLS * 6 * 2), step = COLS / HISTORY, from = HISTORY - rows.length;
    for (let j = 0; j < 6; j++) {
      const top = Math.max(...rows.map((r) => r[j]), 0.01), typical = rows.slice(0, CALM).map((r) => r[j]).sort((a, b) => a - b)[Math.floor(Math.min(rows.length, CALM) / 2)] || 0.01;
      const high = rows.map((r, i) => 0.35 * Math.min(1.2, r[j] / Math.max(typical * 3, top * 0.25)) + 1.25 * Math.log1p(Math.max(0, (marks[i]?.blame[j] ?? 0) - 1.5) * Math.min(1, marks[i]?.score ?? 0)));
      const hot = rows.map((_, i) => Math.min(1, (Math.log1p(Math.max(0, (marks[i]?.blame[j] ?? 0) - 1.5)) / 3) * Math.min(1, marks[i]?.score ?? 0)));
      for (let c = 0; c < COLS; c++) {
        const i = c / step - from, a = Math.floor(i), p = i - a;
        if (a < 0 || a >= rows.length) continue;
        const b = Math.min(rows.length - 1, a + 1), s = p * p * (3 - 2 * p);
        out[(j * COLS + c) * 2] = high[a] + (high[b] - high[a]) * s;
        out[(j * COLS + c) * 2 + 1] = hot[a] + (hot[b] - hot[a]) * s;
      }
    }
    view.load(out, 6, 2.1, true);
  }

  $("live-go").onclick = () => {
    if (state === "burning") return finish(true);
    if (state === "ready" || (state === "done" && judge)) {
      state = "burning";
      began = performance.now();
      hit = {};
      strikes = { ours: 0, jank: 0, stutter: 0 };
      $("race").hidden = true;
      return say("Overloading your device…", "Your processor is getting busier every second.", "Stop");
    }
    state = "listening";
    rows = [];
    paces = [];
    marks = [];
    $("live").classList.add("on");
  };

  return {
    enter() {
      active = true;
      lastFrame = tick = 0;
      gaps = [];
      work = [];
      beat();
      paint();
    },
    leave() {
      active = false;
      clearTimeout(timer);
      if (state === "burning") finish(true);
      if (state === "listening" || state === "training") { // half-heard calm is no use
        state = "idle";
        epoch++;
        rows = [];
        paces = [];
    paces = [];
        marks = [];
        say("Now it listens to you.", "You left while it was learning. Start again when you are ready.", "Start listening");
      }
    },
    // Runs inside every animation frame while this part is on screen
    frame(now) {
      started = performance.now();
      after.port2.postMessage(0);
      if (lastFrame) gaps.push(now - lastFrame);
      lastFrame = now;
      if (state === "burning") {
        const until = started + PEAK * Math.min(1, (now - began) / 1000 / RAMP) ** 1.3;
        while (performance.now() < until); // the overload is real
      }
      if (!tick) tick = now;
      if (state !== "idle" && now - tick >= 200 && gaps.length) {
        tick = now;
        sample(now);
      }
      return Math.min(1, (now - tick) / 200);
    },
  };
}
