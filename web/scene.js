// A landscape made of telemetry: one ridge per metric, time running left to right, height and heat showing how surprised the model is
import * as T from "./vendor/three.js";
import { still } from "./ui.js";

export const COLS = 600, WIDTH = 46;
const MAX_ROWS = 38, WAVES = 3;
export const atX = (u) => (u - 0.5) * WIDTH;

const FIELD = /* glsl */ `
  uniform sampler2D uA, uB;
  uniform float uMix, uNow, uRows, uSpacing, uShift, uTime;
  uniform vec4 uWaves[${WAVES}]; // x, z, age, power
  vec2 field(float col, float row) {
    ivec2 at = ivec2(int(clamp(col, 0., ${COLS - 1}.)), int(row));
    return mix(texelFetch(uA, at, 0).rg, texelFetch(uB, at, 0).rg, uMix);
  }
  float placeZ(float row) { return (row - (uRows - 1.) * .5) * -uSpacing; }
  float ripple(vec2 p, out float glow) {
    float y = 0.; glow = 0.;
    for (int i = 0; i < ${WAVES}; i++) {
      vec4 w = uWaves[i];
      if (w.w <= 0.) continue;
      float d = length(p - w.xy) - w.z * 15., fade = w.w * exp(-w.z * 1.15);
      float shape = exp(-pow(d / (d > 0. ? .9 : 3.6), 2.));
      y += sin(d * 2.1) * shape * fade;
      glow += exp(-pow(d / .55, 2.)) * fade;
    }
    return y;
  }`;

const HEAT = /* glsl */ `
  vec3 heat(float h) {
    vec3 calm = vec3(.42, .43, .41), amber = vec3(1.5, .62, .1), red = vec3(2.6, .3, .06);
    return h < .5 ? mix(calm, amber, smoothstep(.04, .5, h)) : mix(amber, red, smoothstep(.5, 1., h));
  }`;

const FINISH = "\n#include <tonemapping_fragment>\n#include <colorspace_fragment>\n";

export function createScene(canvas) {
  const renderer = new T.WebGLRenderer({ canvas, antialias: true, powerPreference: "high-performance" });
  renderer.toneMapping = T.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.15;
  const scene = new T.Scene(), camera = new T.PerspectiveCamera(38, 1, 0.1, 200);

  const grid = () => {
    const t = new T.DataTexture(new Float32Array(COLS * MAX_ROWS * 2), COLS, MAX_ROWS, T.RGFormat, T.FloatType);
    t.minFilter = t.magFilter = T.NearestFilter;
    t.needsUpdate = true;
    return t;
  };
  const uniforms = {
    uA: { value: grid() }, uB: { value: grid() }, uMix: { value: 1 }, uNow: { value: 1 }, uRows: { value: MAX_ROWS }, uSpacing: { value: 0.62 }, uShift: { value: 0 }, uTime: { value: 0 },
    uWaves: { value: Array.from({ length: WAVES }, () => new T.Vector4()) }, uLow: { value: new T.Color() }, uHigh: { value: new T.Color() }, uSun: { value: new T.Vector3(0.5, 0.42, 0) }, uAspect: { value: 1 }, uPixel: { value: 1 },
  };

  // Sky: weather that follows the score
  const sky = new T.Mesh(new T.PlaneGeometry(2, 2), new T.ShaderMaterial({
    uniforms, depthTest: false, depthWrite: false,
    vertexShader: "varying vec2 vUv; void main() { vUv = uv; gl_Position = vec4(position.xy, 1., 1.); }",
    fragmentShader: `varying vec2 vUv; uniform vec3 uLow, uHigh, uSun; uniform float uAspect;
      float noise(vec2 p) { return fract(sin(dot(p, vec2(12.9898, 78.233))) * 43758.5453); }
      void main() {
        float up = smoothstep(.18, 1., vUv.y);
        vec2 d = (vUv - uSun.xy) * vec2(uAspect * .55, 1.35);
        vec3 c = mix(uLow, uHigh, pow(up, .55));
        c += uLow * 2.4 * exp(-dot(d, d) * 7.) * uSun.z;
        c += (noise(gl_FragCoord.xy) - .5) * .006;
        gl_FragColor = vec4(max(c, 0.), 1.);
        ${FINISH}
      }`,
  }));
  sky.frustumCulled = false;
  sky.renderOrder = -2;

  // Ridges: each instance is a curtain hanging from its line, so near ones hide far ones
  const strip = new T.InstancedBufferGeometry(), place = new Float32Array(COLS * 6), index = [];
  for (let c = 0; c < COLS; c++) {
    place.set([c, 1, 0, c, 0, 0], c * 6);
    if (c) index.push(c * 2 - 2, c * 2 - 1, c * 2, c * 2, c * 2 - 1, c * 2 + 1);
  }
  strip.setAttribute("position", new T.BufferAttribute(place, 3));
  strip.setIndex(index);
  strip.instanceCount = MAX_ROWS;
  const ridges = new T.Mesh(strip, new T.ShaderMaterial({
    uniforms, side: 2,
    vertexShader: `${FIELD}
      varying float vEdge, vHeat, vWritten, vGlow, vFar;
      void main() {
        float row = float(gl_InstanceID), u = position.x / ${COLS - 1}.;
        vec2 f = field(position.x, row);
        vec3 p = vec3((u - .5) * ${WIDTH}. - uShift, 0., placeZ(row));
        float written = smoothstep(uNow + .012, uNow - .004, u), glow;
        float y = f.x * written + ripple(p.xz, glow);
        p.y = mix(-30., y, position.y);
        vEdge = y - p.y;
        vHeat = f.y * written;
        vWritten = written;
        vGlow = glow;
        vec4 v = modelViewMatrix * vec4(p, 1.);
        vFar = smoothstep(14., 52., -v.z);
        gl_Position = projectionMatrix * v;
      }`,
    fragmentShader: `${HEAT} uniform vec3 uLow, uHigh; varying float vEdge, vHeat, vWritten, vGlow, vFar;
      void main() {
        float px = vEdge / max(fwidth(vEdge), 1e-5), line = 1. - smoothstep(.9, 2.1, px);
        vec3 hot = heat(vHeat), body = mix(vec3(.0035), uLow * .16, vFar);
        body += hot * exp(-vEdge * 2.6) * (.03 + vHeat * .34);
        vec3 ink = hot * mix(.16, 1., vWritten) + vec3(1.6, .75, .2) * vGlow;
        gl_FragColor = vec4(mix(body, mix(ink, uLow * .8, vFar * .55), line), 1.);
        ${FINISH}
      }`,
  }));
  ridges.frustumCulled = false;

  // Embers rise wherever the model is alarmed
  const COUNT = 1400, seeds = new Float32Array(COUNT * 3).map(() => Math.random()), dust = new T.BufferGeometry();
  dust.setAttribute("position", new T.BufferAttribute(seeds, 3));
  const embers = new T.Points(dust, new T.ShaderMaterial({
    uniforms, transparent: true, depthWrite: false, blending: T.AdditiveBlending,
    vertexShader: `${FIELD} uniform float uPixel; varying float vA, vH;
      void main() {
        float row = floor(position.x * uRows), life = fract(position.z + uTime * (.09 + position.y * .1)), col = fract(position.y * 7.31) * ${COLS - 1}.;
        vec2 f = field(col, row);
        float u = col / ${COLS - 1}., on = step(u, uNow) * smoothstep(.3, .75, f.y);
        vec3 p = vec3((u - .5) * ${WIDTH}. - uShift + sin(uTime * .7 + position.z * 40.) * .35 * life, f.x + life * (2. + 4. * position.y), placeZ(row));
        vec4 v = modelViewMatrix * vec4(p, 1.);
        vA = on * sin(life * 3.1416) * .8;
        vH = f.y;
        gl_Position = on > 0. ? projectionMatrix * v : vec4(2., 2., 2., 1.);
        gl_PointSize = uPixel * (34. + 34. * position.x) / -v.z;
      }`,
    fragmentShader: `${HEAT} varying float vA, vH; void main() { float d = length(gl_PointCoord - .5); gl_FragColor = vec4(heat(vH) * smoothstep(.5, .0, d) * vA, 1.); ${FINISH} }`,
  }));
  embers.frustumCulled = false;

  // The name stands behind the range, so the mountains rise in front of it
  const board = document.createElement("canvas");
  board.width = 2048;
  board.height = 512;
  const pen = board.getContext("2d");
  pen.font = '600 400px "Host Grotesk", Arial, sans-serif';
  pen.letterSpacing = "-20px";
  pen.fillStyle = "#fff";
  pen.textAlign = "center";
  pen.textBaseline = "alphabetic";
  pen.fillText("foreshock", 1014, 372, 2030);
  const words = new T.CanvasTexture(board);
  words.colorSpace = T.SRGBColorSpace;
  words.anisotropy = 8;
  const title = new T.Mesh(new T.PlaneGeometry(48, 12), new T.MeshBasicMaterial({ map: words, transparent: true, color: new T.Color(0.62, 0.6, 0.55), depthWrite: false }));
  title.position.set(0, 5.6, -13.2);
  title.renderOrder = -1;
  scene.add(sky, title, ridges, embers);

  const target = new T.WebGLRenderTarget(8, 8, { type: T.HalfFloatType, samples: 4 });
  const composer = new T.EffectComposer(renderer, target), bloom = new T.UnrealBloomPass(new T.Vector2(8, 8), 0.5, 0.65, 0.8);
  composer.addPass(new T.RenderPass(scene, camera));
  composer.addPass(bloom);
  composer.addPass(new T.OutputPass());

  let quality = matchMedia("(max-width: 700px)").matches ? 1 : 2, waves = [], shake = 0, blend = 1;
  function resize() {
    const w = canvas.clientWidth, h = canvas.clientHeight;
    if (!w) return;
    const ratio = Math.min(devicePixelRatio || 1, [0.75, 1.5, 1.75][quality]);
    renderer.setPixelRatio(ratio);
    renderer.setSize(w, h, false);
    composer.setPixelRatio(ratio);
    composer.setSize(w, h);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    uniforms.uAspect.value = w / h;
    uniforms.uPixel.value = (ratio * h) / 800;
  }
  new ResizeObserver(resize).observe(canvas);

  const look = new T.Vector3();
  return {
    title,
    // values: rows of [height, heat] pairs, COLS wide. The old range melts into the new one.
    load(values, rows, spacing, instant) {
      const { uA, uB } = uniforms;
      if (instant) blend = 1;
      else {
        const a = uA.value.image.data, b = uB.value.image.data;
        for (let i = 0; i < a.length; i++) a[i] += (b[i] - a[i]) * uniforms.uMix.value;
        uA.value.needsUpdate = true;
        blend = still.matches ? 1 : 0;
      }
      uB.value.image.data.fill(0);
      uB.value.image.data.set(values);
      uB.value.needsUpdate = true;
      uniforms.uRows.value = strip.instanceCount = rows;
      uniforms.uSpacing.value = spacing;
    },
    shock(u, row, power) {
      if (still.matches) return;
      waves = [...waves, { x: atX(u), z: (row - (uniforms.uRows.value - 1) / 2) * -uniforms.uSpacing.value, age: 0, power }].slice(-WAVES);
      shake = Math.max(shake, power > 1 ? 1 : 0);
    },
    slower() { // called when frames run long
      if (quality > 0) quality--;
      resize();
      return quality;
    },
    render(dt, { now, shift = 0, eye, focus, low, high, sun }) {
      uniforms.uTime.value += still.matches ? 0 : dt;
      uniforms.uNow.value = now;
      uniforms.uShift.value = shift;
      blend = Math.min(1, blend + dt / 1.4);
      uniforms.uMix.value = blend * blend * (3 - 2 * blend);
      uniforms.uLow.value.copy(low);
      uniforms.uHigh.value.copy(high);
      uniforms.uSun.value.set(...sun);
      waves.forEach((w) => (w.age += dt));
      waves = waves.filter((w) => w.age < 4);
      uniforms.uWaves.value.forEach((v, i) => (waves[i] ? v.set(waves[i].x, waves[i].z, waves[i].age, waves[i].power) : v.set(0, 0, 0, 0)));
      shake *= Math.exp(-dt * 2.2);
      title.scale.setScalar(Math.min(1, camera.aspect / 1.5) ** 0.68);
      const time = uniforms.uTime.value, back = Math.max(1, 1.25 / camera.aspect) ** 0.72; // stand further back on tall screens
      camera.position.set(eye[0], eye[1] * (1 + (back - 1) * 0.5), eye[2] * back);
      camera.position.x += Math.sin(time * 61) * shake * 0.3;
      camera.position.y += Math.sin(time * 73) * shake * 0.22;
      camera.lookAt(look.set(...focus));
      quality ? composer.render(dt) : renderer.render(scene, camera);
    },
  };
}
export const shade = (hex) => new T.Color(hex);
