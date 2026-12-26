// The film: scroll position drives the clock of one server's last three hours
import { prepare, simulate, FAULTS } from "./engine.js";
import { COLS, atX, shade } from "./scene.js";
import { $, CHECKS, PLAIN, getJSON, el, groupOf, minutes, still } from "./ui.js";

const ROWS = 38, LENGTH = 120;
const smooth = (p) => p * p * (3 - 2 * p), mix = (a, b, p) => a + (b - a) * p;

// Height is surprise beyond each metric's own quiet level, with the reading's fine grain underneath
function landscape(run, m, order, lift) {
  const out = new Float32Array(COLS * ROWS * 2);
  order.forEach((j, row) => {
    const quiet = [], blame = [];
    let mean = 0, sq = 0;
    for (let t = 0; t < run.total; t++) {
      const v = run.x[t * m + j];
      blame.push(run.blame[t * m + j]);
      if (t >= run.onset) continue;
      quiet.push(blame[t]);
      mean += v / run.onset;
      sq += (v * v) / run.onset;
    }
    const usual = Math.max(1.2, quiet.sort((a, b) => a - b)[Math.floor(quiet.length * 0.9)]), gain = Math.max(Math.sqrt(Math.max(0, sq - mean * mean)), 0.006);
    const high = [], hot = [], series = (t) => run.x[Math.min(run.total - 1, Math.max(0, t)) * m + j];
    for (let t = 0; t < run.total; t++) {
      const extra = Math.log1p(Math.max(0, blame[t] - usual));
      high.push(0.34 * Math.tanh(Math.abs(run.x[t * m + j] - mean) / gain / 4) + extra * lift * (1.15 + 0.3 * Math.tanh((series(t) - (series(t - 4) + series(t - 2) + series(t + 2) + series(t + 4)) / 4) / gain / 1.5)));
      hot.push(Math.min(1, extra / 2.3));
    }
    for (let c = 0; c < COLS; c++) { // soften between minutes
      const t = (c / (COLS - 1)) * (run.total - 1);
      let h = 0, q = 0, sum = 0;
      for (let k = Math.max(0, Math.ceil(t - 3)); k <= Math.min(run.total - 1, t + 3); k++) {
        const w = Math.exp(-((k - t) ** 2) / 0.7);
        h += high[k] * w;
        q += hot[k] * w;
        sum += w;
      }
      out[(row * COLS + c) * 2] = h / sum;
      out[(row * COLS + c) * 2 + 1] = q / sum;
    }
  });
  return out;
}

export async function film(view) {
  const lab = prepare(await getJSON("data/server.json")), m = lab.metrics.length, beats = [...document.querySelectorAll(".beat")];
  let fault = "Memory leak", run, order, fixed = false, place = 0, last = null, suspect = 0, lift = 1;

  function play(instant) {
    run = simulate(lab, fault, LENGTH, fixed ? run.foreshock + 1 : Infinity);
    if (!fixed) { // loudest metrics in the middle, like a mountain range
      const total = Array.from({ length: m }, (_, j) => { let s = 0; for (let t = run.onset; t < run.total; t++) s += Math.max(0, run.blame[t * m + j] - 1.5); return s; });
      const loud = [...total.keys()].sort((a, b) => total[b] - total[a]);
      order = [];
      loud.forEach((j, i) => (i % 2 ? order.push(j) : order.unshift(j)));
      const quiet = (j) => { let s = 0; for (let t = 0; t < run.onset; t++) s += run.blame[t * m + j]; return s / run.onset; };
      const at = (j) => { let s = 0; for (let t = run.foreshock - 4; t <= run.foreshock; t++) s += run.blame[t * m + j]; return s / 5 - quiet(j); };
      lift = Math.min(2, Math.max(1, 2.6 / Math.log1p(Math.max(...run.blame.subarray(run.onset * m))))); // quieter faults get a closer look
      suspect = [...total.keys()].sort((a, b) => at(b) - at(a))[0];
    }
    view.load(landscape(run, m, order, lift), ROWS, 0.62, instant);
    const left = (hit) => (hit === null ? null : run.total - hit), early = left(run.foreshock);
    if (!fixed) {
      const rule = left(run.rule), plain = left(run.template);
      const say = {
        fault: { "Memory leak": "a memory leak", "Disk stall": "a stalling disk", "Connection leak": "a connection leak", "Retry storm": "a retry storm", "Runaway CPU": "a runaway process" }[fault],
        early, suspect: PLAIN[lab.metrics[suspect]], check: CHECKS[groupOf(suspect)],
        others: `${rule === null ? "Rules tuned for this very server never notice." : `Rules tuned for this very server speak up with ${minutes(rule)} left.`} ${plain === null ? "The usual 90% alert never makes a sound." : `The usual 90% alert gets ${minutes(plain)}.`}`,
      };
      document.querySelectorAll("[data-f]").forEach((n) => (n.textContent = say[n.dataset.f]));
    }
    document.body.classList.toggle("fixed", fixed);
  }

  const buttons = Object.keys(FAULTS).map((name) => el("button", { type: "button", textContent: name, ariaPressed: String(name === fault), onclick() {
    fault = name;
    fixed = false;
    buttons.forEach((b) => (b.ariaPressed = String(b === this)));
    play();
    view.shock(0.9, 19, 1);
  } }));
  $("faults").append(...buttons);
  const glide = (n) => beats[n].scrollIntoView({ behavior: still.matches ? "auto" : "smooth", block: "center" });
  $("fix").onclick = () => {
    fixed = true;
    play();
    view.shock(run.foreshock / run.total, order.indexOf(suspect), 0.9);
    setTimeout(() => glide(4), still.matches ? 0 : 1500);
  };
  $("back").onclick = () => glide(3);
  $("again").onclick = () => {
    fixed = false;
    play();
    glide(3);
  };
  play(true);

  // One shot per beat: minute shown, where the camera stands and looks, and the weather
  const weather = {
    ruin: [shade("#6b2413"), shade("#0b090b"), 0.8], night: [shade("#1d2c38"), shade("#07090c"), 0.35], tense: [shade("#59381a"), shade("#0a0a0d"), 0.7], dawn: [shade("#35474f"), shade("#0c1218"), 0.7],
  };
  function shot(i) {
    const f = run.foreshock, x = (t) => atX(t / run.total), calm = fixed && i > 2;
    return [
      { now: run.total + 4, eye: [0, 5, 25], focus: [0, innerWidth < innerHeight ? -1.5 : 3.4, 0], sky: weather.ruin, sun: [0.5, 0.3] },
      { now: 44, eye: [x(44) - 5, 3.6, 17.5], focus: [x(44) - 1, 3.2, 0], sky: weather.night, sun: [0.7, 0.4] },
      { now: run.onset + 8, eye: [x(68) - 5, 2.7, 15.5], focus: [x(68) - 1.5, 3.3, 0], sky: weather.night, sun: [0.7, 0.4] },
      { now: f + 2, eye: [x(f) - 8, 4.3, 16.5], focus: [x(f) - 4, 4, 0], sky: calm ? weather.night : weather.tense, sun: [0.68, 0.42] },
      { now: mix(f, run.total, 0.55), eye: [x(mix(f, run.total, 0.55)) - 9, 5.6, 18], focus: [x(mix(f, run.total, 0.55)) - 5, 4.6, 0], sky: calm ? weather.night : weather.tense, sun: [0.7, 0.42] },
      { now: run.total + 4, eye: [7, 4.4, 21], focus: [5, 5, 0], sky: calm ? weather.dawn : weather.ruin, sun: [0.66, 0.36] },
    ][i];
  }

  return {
    // Where the page is scrolled to, as a fractional beat
    frame(dt) {
      const middle = innerHeight * 0.38, centres = beats.map((b) => { const r = b.getBoundingClientRect(); return r.top + r.height / 2; });
      let goal = beats.length - 1;
      for (let i = 0; i < beats.length - 1; i++) if (centres[i + 1] > middle) {
        goal = i + Math.min(1, Math.max(0, (middle - centres[i]) / (centres[i + 1] - centres[i])));
        break;
      }
      place = still.matches || Math.abs(goal - place) > 2.5 ? goal : place + (goal - place) * (1 - Math.exp(-dt * 5));
      const i = Math.min(beats.length - 2, Math.floor(place)), a = shot(i), b = shot(i + 1), p = smooth(Math.min(1, Math.max(0, (place - i - 0.1) / 0.8)));
      const now = mix(a.now, b.now, p), crossed = (t) => last !== null && last < t && now >= t && now - last < 40;
      if (!fixed && i > 0 && crossed(run.foreshock)) view.shock(run.foreshock / run.total, order.indexOf(suspect), 1);
      if (!fixed && i > 0 && crossed(run.total - 1)) view.shock(0.97, 19, 2.2);
      last = now;
      view.title?.material && (view.title.material.opacity = Math.max(0, 1 - place * 2.2));
      $("clock").style.opacity = Math.min(1, place * 3);
      const left = Math.max(0, Math.round(run.total - now));
      $("clock").textContent = left ? `−${Math.floor(left / 60)}:${String(left % 60).padStart(2, "0")}` : fixed ? "still up" : "0:00";
      $("clock").classList.toggle("over", !left && !fixed);
      return {
        now: now / run.total, eye: a.eye.map((v, k) => mix(v, b.eye[k], p)), focus: a.focus.map((v, k) => mix(v, b.focus[k], p)),
        low: a.sky[0].clone().lerp(b.sky[0], p), high: a.sky[1].clone().lerp(b.sky[1], p), sun: [mix(a.sun[0], b.sun[0], p), mix(a.sun[1], b.sun[1], p), mix(a.sky[2], b.sky[2], p)],
      };
    },
    restore: () => view.load(landscape(run, m, order, lift), ROWS, 0.62, true),
  };
}
