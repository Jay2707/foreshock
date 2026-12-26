// 117 real incidents as lines; the slider trades false alarms for catches, read off the benchmark's own curves
import { $, el, getJSON, percent } from "./ui.js";

const upTo = (curve, budget) => curve.filter(([p]) => p <= budget).at(-1)?.[1] ?? 0;

export async function proof() {
  const r = await getJSON("data/results.json"), by = Object.fromEntries(r.systems.map((s) => [s.key, s])), total = r.data.sustained;
  const missed = (list) => 1 - list.reduce((a, b) => a + b, 0) / list.length, f = r.faults;
  const say = {
    days: r.data.server_days, gap: r.recall_gap_ci.map((v) => Math.round(v * 100)).join(" to "), top1: percent(r.blame.top1), chance: percent(r.blame.chance),
    forest: percent(by.forest.recall), autoencoder: percent(by.autoencoder.recall), drift: percent(by.drift.recall), all: percent(by.foreshock.recall),
    warning: f.median_warning, runs: f.runs.toLocaleString("en"), overTemplate: f.template.median_earlier, overRule: f.median_earlier,
    missed: percent(missed(f.by_fault.map((x) => x.foreshock.caught))), ruleMissed: percent(missed(f.by_fault.map((x) => x.rule.caught))), lead: r.real_lead.median,
  };
  document.querySelectorAll("[data-n]").forEach((n) => (n.textContent = say[n.dataset.n]));

  // A fixed scatter of heights, so the rows read as a trace. Only lit or unlit carries meaning.
  const tall = Array.from({ length: total }, (_, i) => 45 + 55 * Math.abs(Math.sin(i * 12.9898) * Math.cos(i * 4.1)));
  const order = [...tall.keys()].sort((a, b) => Math.sin(a * 78.233) - Math.sin(b * 78.233));
  const rows = [["foreshock", $("ours")], ["rule", $("rules")]].map(([key, box]) => {
    const lines = tall.map((h, i) => el("i", { style: `height:${h}%;transition-delay:${i * 3}ms` }));
    box.querySelector("div").append(...lines);
    return (budget, own) => {
      const recall = own ? by[key].recall : upTo(by[key].curve, budget), lit = Math.round(recall * total);
      order.forEach((i, n) => lines[i].classList.toggle("lit", n < lit));
      box.querySelector("b").textContent = percent(recall);
      box.querySelector("small").textContent = `${lit} of ${total}`;
    };
  });
  const stops = [0.1, 0.2, 0.35, 0.5, 0.75, 1, by.foreshock.pages_per_day, 2, 3], slider = $("budget");
  slider.max = stops.length - 1;
  slider.value = 6;
  slider.oninput = () => {
    const n = Number(slider.value), v = stops[n];
    rows.forEach((row) => row(v, n === 6));
    const words = `${v < 1 ? Number(v.toFixed(2)) : v.toFixed(1)} a day per server`;
    $("budget-note").textContent = words;
    slider.setAttribute("aria-valuetext", words);
  };
  slider.oninput();
}
