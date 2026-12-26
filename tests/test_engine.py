"""The browser must run the same detector as Python, on the exact files the page ships."""
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

WEB = Path(__file__).parents[1] / "web"
RUN = """
import { prepare, simulate, FAULTS } from %s;
import { readFileSync } from "node:fs";
const d = JSON.parse(readFileSync(process.argv[1]));
const r = simulate(prepare(d), d.check.fault, d.check.minutes);
console.log(JSON.stringify({ fused: [...r.fused.slice(d.leadIn)], faults: FAULTS }));
"""


@pytest.mark.skipif(not shutil.which("node"), reason="needs Node")
def test_browser_matches_python():
    lab = WEB / "data/server.json"
    script = RUN % json.dumps((WEB / "engine.js").as_uri())
    got = json.loads(subprocess.check_output(["node", "--input-type=module", "-e", script, str(lab)]))
    np.testing.assert_allclose(got["fused"], json.loads(lab.read_text())["check"]["fused"], atol=2e-3, rtol=1e-3)

    from foreshock.faults import FAULTS
    assert got["faults"] == json.loads(json.dumps(FAULTS))


@pytest.mark.skipif(not shutil.which("node"), reason="needs Node")
def test_a_fix_drains_the_fault_and_leaves_the_past_alone():
    script = """
import { prepare, simulate } from %s;
import { readFileSync } from "node:fs";
const lab = prepare(JSON.parse(readFileSync(process.argv[1])));
const [healthy, broken, fixed] = [simulate(lab, null, 120), simulate(lab, "Memory leak", 120), simulate(lab, "Memory leak", 120, 110)];
console.log(JSON.stringify([healthy, broken, fixed].map((r) => [...r.x])));
""" % json.dumps((WEB / "engine.js").as_uri())
    lab = WEB / "data/server.json"
    out = subprocess.check_output(["node", "--input-type=module", "-e", script, str(lab)])
    healthy, broken, fixed = (np.array(r).reshape(180, 38) for r in json.loads(out))
    np.testing.assert_array_equal(fixed[:111], broken[:111])
    assert np.abs(fixed[-1] - healthy[-1]).max() < 0.01 < np.abs(broken[-1] - healthy[-1]).max()


def node(script, *args):
    return json.loads(subprocess.check_output(["node", "--input-type=module", "-e", script.replace("WEB", (WEB / "detect.js").as_uri()), *args]))


@pytest.mark.skipif(not shutil.which("node"), reason="needs Node")
def test_csv_reader_handles_messy_files():
    got = node("""
import { parseTable } from "WEB";
const rows = Array.from({ length: 300 }, (_, i) => `2026-01-01 00:${i};"a;b";${i === 5 ? "" : i % 7};3;${200 + (i % 9)}%`);
const t = parseTable("\\uFEFFtime;name;load;fixed;cpu\\r\\n" + rows.join("\\r\\n"));
const leak = parseTable("used\\n" + rows.map((_, i) => (i * 37) % 101).join("\\n"));
const errors = ["", "a,b\\n1,2", "a\\n" + "x\\n".repeat(300)].map((s) => { try { parseTable(s); return null; } catch (e) { return e.message; } });
console.log(JSON.stringify({ names: t.names, label: t.labels[3], filled: t.x[5 * t.m], cpu: t.x[1], notes: t.notes, leak: leak.names, errors }));
""".replace("\\\\", "\\"))
    assert got["names"] == ["load", "cpu"] and got["label"] == "2026-01-01 00:3"
    assert got["filled"] == 4 and got["cpu"] == 200  # a gap repeats the last reading
    assert "name" in got["notes"][0] and "fixed" in got["notes"][0]
    assert got["leak"] == ["used"] and all(got["errors"])


@pytest.mark.skipif(not shutil.which("node"), reason="needs Node")
def test_browser_training_finds_the_real_incident_in_the_example():
    found = node("""
import { detect, findings, parseTable } from "WEB";
import { readFileSync } from "node:fs";
const table = parseTable(readFileSync(process.argv[1], "utf8")), r = await detect(table);
console.log(JSON.stringify(findings(r, 1.5)));
""", str(WEB / "data/sample.csv"))
    assert len(found) == 1 and 2100 <= found[0]["start"] <= 2115  # labelled onset is minute 2,100


@pytest.mark.skipif(not shutil.which("node"), reason="needs Node")
def test_live_models_stay_quiet_when_calm_and_hear_a_slow_climb():
    quiet, heard = node("""
import { learn, HOLD } from "%s";
let seed = 7;
Math.random = () => ((seed = (seed * 16807) %% 2147483647) / 2147483647);
const noise = () => Math.random() + Math.random() - 1;
const frame = (load) => [17 + 1.5 * noise() + load, 1 + 0.5 * Math.random() + load / 6, 3 + 0.4 * noise() + load, 2 + noise() + load / 2, 0.4 + 0.05 * noise(), 1 + 0.3 * noise() + load];
const judge = await learn(Array.from({ length: 100 }, (_, i) => frame(i === 40 ? 120 : 0))); // one hiccup while learning
const first = (rows) => { let run = 0; return rows.findIndex((r) => (run = judge(r).score > 1 ? run + 1 : 0) >= HOLD); };
console.log(JSON.stringify([first(Array.from({ length: 300 }, () => frame(0))), first(Array.from({ length: 100 }, (_, i) => frame(i)))]));
""" % (WEB / "live.js").as_uri())
    assert quiet == -1  # a calm minute, no alarm
    assert 0 <= heard < 50  # a 50 ms alert needs a slowdown of about 33 ms; the page only stutters near 80
