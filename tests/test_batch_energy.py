"""End-to-end check of the Apple path in exp_batch_energy, using stand-in tools.

A fake `llama-batched-bench` announces the true power of each phase in a file, and a
fake `powermetrics` reports its average over every interval. The script should recover
the known decode and prefill power. This does not check real powermetrics output.
"""

import json
import os
import stat
import subprocess
import sys

import pytest

POWERMETRICS = '''
import os, plistlib, sys, time
interval = int(sys.argv[sys.argv.index("-i") + 1]) / 1000
open(os.environ["FAKE_PID"], "w").write(str(os.getpid()))
def watts():
    try: return float(open(os.environ["FAKE_POWER"]).read() or 2)
    except (FileNotFoundError, ValueError): return 2.0
last, first = time.perf_counter(), True
while True:
    seen = []
    while time.perf_counter() - last < interval:
        seen.append(watts()); time.sleep(0.005)
    now = time.perf_counter(); w = 1000 * sum(seen) / len(seen)
    doc = plistlib.dumps({"elapsed_ns": int((now - last) * 1e9), "thermal_pressure": "Nominal",
        "processor": {"cpu_power": w * .25, "gpu_power": w * .75, "combined_power": w}})
    last = now
    nul = b"\\0"
    out = doc + nul if os.environ["FAKE_NUL"] == "after" else (b"" if first else nul) + doc
    first = False
    try: os.write(1, out)
    except BrokenPipeError: sys.exit(0)
'''

BENCH = '''
import json, os, sys, time
def phase(watts, seconds):
    tmp = os.environ["FAKE_POWER"] + ".tmp"
    open(tmp, "w").write(str(watts)); os.replace(tmp, os.environ["FAKE_POWER"])
    t = time.perf_counter(); time.sleep(seconds); return time.perf_counter() - t
print("loading"); phase(5, 0.5)
for b in map(int, sys.argv[sys.argv.index("-npl") + 1].split(",")):
    pp, tg = phase(40, 1.2), phase(20 + b, 1.5)
    print(json.dumps({"pl": b, "t_pp": pp, "t_tg": tg}), flush=True)
phase(2, 0.3)
'''


@pytest.mark.skipif(os.name != "posix", reason="uses shebang scripts")
@pytest.mark.parametrize("nul", ["after", "between"])
def test_apple_path_recovers_known_power(tmp_path, nul):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    py = f"#!{sys.executable}\n"
    sh = "#!/bin/sh\n"
    for name, body in {
        "powermetrics": py + POWERMETRICS, "llama-batched-bench": py + BENCH,
        "sudo": sh + '[ "$1" = -v ] && exit 0\nshift\nexec "$@"\n',
        "caffeinate": sh + 'shift\nexec "$@"\n',
        "pmset": sh + "echo \"Now drawing from 'AC Power'\"\n",
        "sysctl": sh + "echo Apple Test\n",
    }.items():
        f = bin_dir / name
        f.write_text(body)
        f.chmod(f.stat().st_mode | stat.S_IEXEC)
    model, out = tmp_path / "m.gguf", tmp_path / "out.json"
    model.write_text("x")
    env = dict(os.environ, PATH=f"{bin_dir}{os.pathsep}{os.environ['PATH']}", FAKE_NUL=nul,
               FAKE_POWER=str(tmp_path / "power"), FAKE_PID=str(tmp_path / "pid"))
    run = subprocess.run(
        [sys.executable, "-m", "src.experiments.exp_batch_energy", "--device", "apple",
         "--model", str(model), "--out", str(out), "--batches", "1", "8", "--repeats", "1"],
        env=env, capture_output=True, text=True, timeout=60)
    assert run.returncode == 0, run.stdout + run.stderr
    assert "WARNING" not in run.stdout, run.stdout

    d = json.loads(out.read_text())
    assert d["gpu"] == "Apple Test"
    assert d["idle_w"] == pytest.approx(2, abs=0.2)
    assert [t["batch"] for t in d["trials"]] == [1, 8]
    for t in d["trials"]:
        true_w = 20 + t["batch"]
        assert t["decode_w"] == pytest.approx(true_w, rel=0.06)
        assert t["prefill_w"] == pytest.approx(40, rel=0.06)
        assert t["decode_tpj"] == pytest.approx(t["batch"] * 256 / (true_w * t["decode_s"]), rel=0.06)
        assert t["gpu_w"] == pytest.approx(3 * t["cpu_w"], rel=0.01)
    with pytest.raises(ProcessLookupError):        # powermetrics must not be left running
        os.kill(int((tmp_path / "pid").read_text()), 0)
