// One canvas behind the page: it plays the film, then the visitor's own device, then rests
import { film } from "./film.js";
import { listener } from "./listen.js";
import { proof } from "./proof.js";
import { createScene, shade } from "./scene.js";
import { studio } from "./studio.js";
import { $, still } from "./ui.js";

proof().catch(console.error);
new IntersectionObserver((seen, watch) => {
  if (!seen.some((e) => e.isIntersecting)) return;
  watch.disconnect();
  studio();
}, { rootMargin: "400px" }).observe($("studio"));

$("copy").onclick = async () => {
  try {
    await navigator.clipboard.writeText($("commands").textContent);
    $("copy").textContent = "Copied";
  } catch {
    getSelection().selectAllChildren($("commands"));
    $("copy").textContent = "Selected";
  }
  setTimeout(() => ($("copy").textContent = "Copy"), 1800);
};

const nothing = { load() {}, shock() {}, render() {}, slower: () => 0 };
const calm = { low: shade("#2a2620"), high: shade("#08080a"), sun: [0.68, 0.4, 0.55] };

async function start() {
  await document.fonts.load('600 40px "Host Grotesk"').catch(() => {});
  let view = nothing;
  try {
    view = createScene($("scene"));
  } catch (e) { // no WebGL: the words, the live test and everything below still work
    console.warn(e);
    document.body.classList.add("flat");
  }
  const story = await film(view), ears = listener(view);
  let mode = "film", swapping = 0, last = performance.now(), slow = 0, counted = 0;
  document.body.classList.add("ready");

  const wanted = () => (document.hidden || $("proof").getBoundingClientRect().top <= 0 ? "rest" : $("live").getBoundingClientRect().top < innerHeight * 0.55 ? "live" : "film");
  function change(next) {
    if (mode === "live") ears.leave();
    if (next === "film") story.restore();
    if (next === "live") ears.enter();
    if (view.title) view.title.visible = next === "film";
    mode = next;
  }

  function frame(now) {
    requestAnimationFrame(frame);
    const dt = Math.min(0.1, (now - last) / 1000), next = wanted();
    last = now;
    if (next !== mode && !swapping) {
      swapping = now;
      $("scene").style.opacity = 0;
    }
    if (swapping && now - swapping > 260) {
      swapping = 0;
      change(wanted());
      $("scene").style.opacity = 1;
    }
    if (mode === "rest") return;
    if (mode === "film") {
      view.render(dt, story.frame(dt));
      slow += dt; // judge the device while the film plays, never while it is being measured
      if (++counted === 50) {
        if (slow / counted > 0.034) view.slower();
        slow = counted = 0;
      }
      return;
    }
    const drift = ears.frame(now);
    view.render(dt, { now: 1, shift: still.matches ? 0 : drift * (46 / 120), eye: innerWidth < 760 ? [15, 9, 24] : [5, 7.5, 24], focus: innerWidth < 760 ? [15, 9, 0] : [5, 3.2, 0], ...calm });
  }
  requestAnimationFrame(frame);
}
start().catch((e) => {
  console.error(e);
  $("trouble").hidden = false;
});
