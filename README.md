# Foreshock

**Servers tremble before they fail. This feels it first.** [Open the live page](https://jay2707.github.io/foreshock/)

An Isolation Forest and a PyTorch autoencoder learn how each server normally behaves and warn when it starts to drift. On 117 real incidents it caught 75%, against 43% for tuned alert rules with the same number of false alarms.

![Scrolling through the last three hours of a failing server, drawn as a landscape of its readings](docs/demo.gif)

## What you can do on the page

- **Scroll through a failure.** Each ridge is one of 38 readings from a real server, and its height is how much that reading surprises the model. The background is recorded data and the fault is simulated. Choose the fault, fix it when the warning comes, and watch the same hours again without the outage.
- **Break your own device.** The page measures your browser five times a second (frame times, timer delays, processor speed), trains both models on 20 seconds of calm, then overloads your processor until it stutters. In a test run at 60 frames a second it spoke after 1.2 s, a standard 50 ms alert after 12.2 s, and the slowdown was noticeable at 22.4 s. On a choppier renderer it took about 6 s in three runs. In two runs with no load it stayed silent.
- **Move the false-alarm slider** and see which system catches more of the 117 incidents.
- **Drop in a CSV.** Both models train on it in the browser and mark what looks wrong. Nothing is uploaded.

## Results

Measured on 20 production servers over 357 server-days, with every system held to the same false-page rate (1.4 per server per day).

| | Foreshock | Rules tuned per metric |
|---|---|---|
| Real incidents caught (117 lasting 10+ minutes) | **75%** (95% CI 67–84) | 43% (30–60) |
| Caught within 30 minutes of onset | **61%** | 29% |
| Caught at a quieter 0.35 pages a day | **48%** | 31% |

- **Root cause:** in 79% of incidents, the metric the autoencoder blames first is one engineers also blamed. Chance is 25%.
- **Warning before failure:** a median of 34 minutes across 1,600 faults injected into real telemetry. That is 29 minutes earlier than a standard 90% alert (over the 1,380 runs where that alert was not already stuck on) and 5 minutes earlier than rules tuned metric by metric.
- The baseline is favoured on purpose. Its threshold is the best one hindsight can find on the test servers. Foreshock's threshold comes from eight other servers.

## How it works

1. **Subtract the recent past.** Each metric is smoothed over 5 minutes and compared with its own 2-hour and 24-hour averages, giving 76 features that tolerate drift.
2. **Score with two models.** The Isolation Forest finds odd combinations. The denoising autoencoder (76-48-12-48-76) scores the six features it reconstructs worst.
3. **Judge against the last three days.** Both scores are rescaled hourly by their trailing median and 99th percentile, averaged, and paged above one threshold shared by every server.

Every step uses only past data. What each part buys, at the same false-page rate:

| | Incidents caught |
|---|---|
| Isolation Forest alone | 25% |
| Autoencoder alone | 45% |
| Both models | 44% |
| + drift-aware features | 56% |
| + rolling baseline (Foreshock) | **75%** |
| Foreshock without the forest | 73% |

## Run it

```bash
pip install -e ".[dev]"
python -m foreshock download    # Server Machine Dataset, about 480 MB
python -m foreshock benchmark   # about 2 minutes on 4 cores, writes results/benchmark.json
python -m foreshock export      # packs trained models for the page
python -m http.server -d web    # open http://localhost:8000
pytest
```

The trained models for the demo are checked in, so the page works without the download.

| Path | What it holds |
|---|---|
| `foreshock/detector.py` | Features, both models, rolling calibration |
| `foreshock/alerts.py` | Baseline rules and false-page accounting |
| `foreshock/faults.py` | Fault injection |
| `foreshock/evaluate.py` | The benchmark |
| `web/engine.js` | The detector in dependency-free JavaScript, tested against the Python scores |
| `web/live.js`, `web/listen.js` | The live test: models trained on the visitor's own device, and the measurements they use |
| `web/scene.js`, `web/film.js` | The 3D landscape and the scroll story |
| `web/detect.js` | The CSV version: reads the file, trains both models from scratch and scores it |

## Put it online

`web/` is a plain static site with no build step. On GitHub, set **Settings > Pages > Source** to **GitHub Actions** and push to `main`; the workflow does the rest. On Vercel or Netlify, choose `web` as the folder to serve. If you host it elsewhere, change the `og:` addresses in `web/index.html`.

## Limits

- The server results come from recordings. It has not run beside a live production system.
- The live test is a small demonstration of the same idea, not part of the benchmark. Results vary between devices and runs.

- Incident labels mark abnormal behaviour, not outages. "Minutes before failure" therefore comes only from injected faults, and depends on the fault durations used (30, 60, 120 and 240 minutes, equally weighted).
- On the 44 real incidents both systems caught, the median head start was 4 minutes. The gain is mostly the 44 incidents only Foreshock caught (rules alone caught 6).
- Tuned rules miss fewer injected single-resource faults (13% against 22%). Run both.
- 1.4 false pages a day per server is too many to wake someone. Use a quieter threshold or correlate alerts first.
- A very slow failure can be learned as normal. Leaving a gap before the baseline window was tested on the design servers, lowered recall and was dropped.
- An early comparison of about 30 designs looked at all 28 servers before the split was fixed. Repeating it on the eight design servers alone selects the same design.
- The CSV version is a separate, smaller build with shorter windows. On 36 stretches around sustained incidents from the eight design servers it flagged 29 at its default line, with 1.7 false alarms per 1,200 scored rows. It has not been tested on held-out servers or other kinds of data.
- One dataset: 28 servers, five weeks each, metrics already scaled 0 to 1 by the publishers.

## Credits

Telemetry and labels: [Server Machine Dataset](https://github.com/NetManAIOps/OmniAnomaly) (Su et al., KDD 2019, MIT). The release does not name its columns; names follow [Sensors 23(18), 2023](https://doi.org/10.3390/s23187803). 3D: [Three.js](https://threejs.org) (MIT). Fonts: Host Grotesk and DM Mono (OFL).
