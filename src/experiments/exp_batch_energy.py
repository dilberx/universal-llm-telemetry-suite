"""Tokens per joule against concurrency on an NVIDIA GPU or Apple Silicon.

The telemetry suite measures one stream at a time and divides decode tokens/s by
power averaged over the whole process, model load included. This drives llama.cpp's
`llama-batched-bench` instead and charges prefill and decode only for the energy
each one used.

NVIDIA: integrates NVML's instantaneous board power, sampled about every 20 ms. The
NVML total-energy counter would be simpler but is not usable here: under WSL2
with driver 617.42 it advanced at about 145 W while both the average and the
instantaneous power readings showed about 330 W. The counter's own rate is stored
with each trial so the discrepancy stays visible.

Apple Silicon: integrates `combined_power` from `powermetrics`, sampled every 100 ms.
That is an estimate for CPU, GPU and Neural Engine, not DRAM or the whole machine, so
it is not directly comparable to NVIDIA board power. CPU and GPU power are stored
separately because earlier M1 Pro runs in this repo disagree by about 2x.

Each result row is printed when its decode phase ends and carries the prefill and
decode durations, so the two windows are placed backwards from the row's arrival.

Limits: batched-bench feeds tokens without sampling or request churn, so this is a
steady-state upper bound on serving throughput. Energy excludes the rest of the machine.

Run: python -m src.experiments.exp_batch_energy --model <gguf> [--bench <llama-batched-bench>]
On macOS do not put sudo in front: the script asks for it, for powermetrics only.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import plistlib
import shutil
import statistics as st
import subprocess
import threading
import time
from bisect import bisect_left

try:
    import pynvml
except ImportError:          # not needed on macOS
    pynvml = None

BATCHES = {"nvidia": (1, 2, 4, 8, 16, 32, 64, 128), "apple": (1, 2, 4, 8, 16, 32)}
N_PROMPT, N_GEN = 128, 256
NVML_FI_DEV_POWER_INSTANT = 186
MIN_WINDOW_S = 1.0       # shorter windows are too few power updates to trust


class EnergySampler:
    """Timestamped cumulative joules, filled in by a background thread."""

    def __init__(self):
        self.t, self.e = [], []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join(timeout=10)

    def at(self, t: float) -> float:
        i = min(max(bisect_left(self.t, t), 1), len(self.t) - 1)
        t0, t1, e0, e1 = self.t[i - 1], self.t[i], self.e[i - 1], self.e[i]
        return e0 + (e1 - e0) * (t - t0) / (t1 - t0)

    def joules(self, start: float, end: float) -> float:
        return self.at(end) - self.at(start)

    def mean(self, series: list, start: float, end: float) -> float:
        a, b = bisect_left(self.t, start), bisect_left(self.t, end)
        return st.mean(series[a:b] or [series[min(a, len(series) - 1)]])


class NvidiaSampler(EnergySampler):
    """Instantaneous board power from NVML, integrated with the trapezoid rule."""

    columns = (("clock_mhz", "MHz"), ("temp_c", "C"))

    def __init__(self, index: int = 0):
        super().__init__()
        if pynvml is None:
            raise SystemExit("pynvml is not installed")
        pynvml.nvmlInit()
        self.h = pynvml.nvmlDeviceGetHandleByIndex(index)
        self.counter, self.clock, self.temp = [], [], []
        self._w = self._power()

    def _power(self) -> float:
        v = pynvml.nvmlDeviceGetFieldValues(self.h, [NVML_FI_DEV_POWER_INSTANT])[0]
        if v.nvmlReturn != 0:
            raise RuntimeError("instantaneous power is not available on this GPU")
        return v.value.uiVal / 1000.0

    def _run(self):
        while not self._stop.is_set():
            w, now = self._power(), time.perf_counter()
            # Append to t last: readers index the other lists by its length.
            self.counter.append(pynvml.nvmlDeviceGetTotalEnergyConsumption(self.h) / 1000.0)
            self.clock.append(pynvml.nvmlDeviceGetClockInfo(self.h, pynvml.NVML_CLOCK_SM))
            self.temp.append(pynvml.nvmlDeviceGetTemperature(self.h, pynvml.NVML_TEMPERATURE_GPU))
            self.e.append(self.e[-1] + (w + self._w) / 2 * (now - self.t[-1]) if self.t else 0.0)
            self._w = w
            self.t.append(now)
            self._stop.wait(0.02)

    def details(self, start: float, end: float) -> dict:
        a, b = bisect_left(self.t, start), bisect_left(self.t, end) - 1
        return dict(counter_w=(self.counter[b] - self.counter[a]) / (self.t[b] - self.t[a]),
                    clock_mhz=self.mean(self.clock, start, end),
                    temp_c=self.mean(self.temp, start, end))

    def info(self) -> dict:
        return dict(gpu=str(pynvml.nvmlDeviceGetName(self.h)), power_source="nvml board power",
                    power_limit_w=pynvml.nvmlDeviceGetEnforcedPowerLimit(self.h) / 1000)


class AppleSampler(EnergySampler):
    """Chip power from `powermetrics`, which reports the average over each interval."""

    columns = (("cpu_w", "CPU W"), ("gpu_w", "GPU W"))
    INTERVAL_MS = 100

    def __init__(self):
        super().__init__()
        if subprocess.run(["sudo", "-v"]).returncode:
            raise SystemExit("powermetrics needs sudo")
        # -b 0 turns off output buffering, so a sample's arrival time marks its end.
        self.proc = subprocess.Popen(
            ["sudo", "-n", "powermetrics", "--samplers", "cpu_power,gpu_power,thermal",
             "-i", str(self.INTERVAL_MS), "-b", "0", "-f", "plist"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        self.cpu, self.gpu, self.measured_s, self.pressure = [], [], [], []

    def _run(self):
        buf, fd = b"", self.proc.stdout.fileno()
        while not self._stop.is_set():
            chunk = os.read(fd, 65536)
            now = time.perf_counter()
            if not chunk:
                break
            buf += chunk
            *docs, buf = buf.split(b"\0")          # samples are NUL-separated plists
            # The closing tag arrives before the NUL, which comes with the next sample.
            if buf.rstrip().endswith(b"</plist>"):
                docs, buf = docs + [buf], b""
            for doc in docs:
                if doc.strip():
                    self._add(plistlib.loads(doc.strip()), now)
        # powermetrics runs as root, so it cannot be signalled; closing the pipe ends it.
        self.proc.stdout.close()

    def _add(self, p: dict, now: float):
        cpu = p["processor"]
        self.cpu.append(cpu.get("cpu_power", 0.0) / 1000.0)            # mW
        self.gpu.append(cpu.get("gpu_power", 0.0) / 1000.0)
        self.measured_s.append(p["elapsed_ns"] / 1e9)
        self.pressure.append(p.get("thermal_pressure", "unknown"))
        w = cpu["combined_power"] / 1000.0
        self.e.append(self.e[-1] + w * (now - self.t[-1]) if self.t else 0.0)
        self.t.append(now)

    def __enter__(self):
        super().__enter__()
        deadline = time.perf_counter() + 15
        while len(self.t) < 2:
            if not self._thread.is_alive() or time.perf_counter() > deadline:
                err = self.proc.stderr.read().decode() if self.proc.poll() is not None else ""
                raise SystemExit(f"no usable samples from powermetrics. {err}")
            time.sleep(0.05)
        return self

    def __exit__(self, *exc):
        super().__exit__(*exc)
        try:
            self.proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            print("WARNING: powermetrics is still running; stop it with: sudo pkill powermetrics")

    def details(self, start: float, end: float) -> dict:
        a, b = bisect_left(self.t, start), bisect_left(self.t, end)
        return dict(cpu_w=self.mean(self.cpu, start, end), gpu_w=self.mean(self.gpu, start, end),
                    thermal_pressure=sorted(set(self.pressure[a:b + 1])))

    def info(self) -> dict:
        def out(*cmd):
            return subprocess.run(cmd, capture_output=True, text=True).stdout.strip()
        # If samples arrive late or are lost, arrival times stop matching measured time.
        arrival = self.t[-1] - self.t[0]
        ratio = sum(self.measured_s[1:]) / arrival
        gap = max(b - a for a, b in zip(self.t, self.t[1:]))
        if abs(ratio - 1) > 0.05 or gap > 1.0:
            print(f"WARNING: powermetrics timing is off (measured/arrival {ratio:.2f}, "
                  f"longest gap {gap:.2f} s). Do not trust these results.")
        batt = out("pmset", "-g", "batt").splitlines()
        return dict(gpu=out("sysctl", "-n", "machdep.cpu.brand_string"),
                    power_source="powermetrics combined_power (CPU+GPU+ANE)",
                    supply=batt[0] if batt else "", power_settings=out("pmset", "-g"),
                    sample_time_ratio=ratio, longest_sample_gap_s=gap)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", default=shutil.which("llama-batched-bench"))
    ap.add_argument("--model", required=True)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--batches", type=int, nargs="+")
    ap.add_argument("--device", choices=list(BATCHES),
                    default="apple" if platform.system() == "Darwin" else "nvidia")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    a.batches = a.batches or list(BATCHES[a.device])
    if not a.bench:
        ap.error("llama-batched-bench is not on PATH; pass --bench")
    if not os.path.isfile(a.model):
        ap.error(f"no such model: {a.model}")

    order = []
    for r in range(a.repeats):       # alternate direction so heat is not confounded with batch
        order += a.batches if r % 2 == 0 else a.batches[::-1]
    cmd = [a.bench, "-m", a.model, "-ngl", "99", "-fa", "on",
           "-c", str(max(a.batches) * (N_PROMPT + N_GEN)), "-b", "2048", "-ub", "512",
           "-npp", str(N_PROMPT), "-ntg", str(N_GEN), "-npl", ",".join(map(str, order)),
           "--output-format", "jsonl"]

    if a.device == "apple":
        cmd = ["caffeinate", "-i"] + cmd        # keep the Mac awake for the run

    rows, tail = [], []
    with (AppleSampler() if a.device == "apple" else NvidiaSampler()) as s:
        time.sleep(3)
        idle_w = s.joules(s.t[0], s.t[-1]) / (s.t[-1] - s.t[0])
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, bufsize=1)
        for line in proc.stdout:
            now = time.perf_counter()
            tail = (tail + [line.rstrip()])[-30:]
            if line.startswith("{"):
                rows.append((now, json.loads(line)))
        code = proc.wait()
        time.sleep(0.2)
    if code or len(rows) != len(order):
        raise SystemExit(f"bench exit {code}, {len(rows)}/{len(order)} rows\n" + "\n".join(tail))

    trials = []
    for end, r in rows:
        b, mid = r["pl"], end - r["t_tg"]
        start = mid - r["t_pp"]
        dec_j, pre_j = s.joules(mid, end), s.joules(start, mid)
        trials.append(dict(
            batch=b, decode_s=r["t_tg"], prefill_s=r["t_pp"],
            decode_tps=b * N_GEN / r["t_tg"], prefill_tps=b * N_PROMPT / r["t_pp"],
            decode_w=dec_j / r["t_tg"], decode_tpj=b * N_GEN / dec_j,
            prefill_tpj=b * N_PROMPT / pre_j if r["t_pp"] >= MIN_WINDOW_S else None,
            prefill_w=pre_j / r["t_pp"] if r["t_pp"] >= MIN_WINDOW_S else None,
            **s.details(mid, end)))

    # Rows must not overlap: a late or buffered line would misplace its window.
    gaps = [rows[i][0] - rows[i - 1][0] - rows[i][1]["t_pp"] - rows[i][1]["t_tg"]
            for i in range(1, len(rows))]

    print(f"idle {idle_w:.1f} W; gap between rows {min(gaps):.3f} to {max(gaps):.3f} s")
    print(f"{'batch':>5} {'dec tok/s':>10} {'W':>6} {'dec T/J':>8} {'min-max':>13} "
          f"{'pre tok/s':>10} {'pre T/J':>8} " + " ".join(f"{h:>6}" for _, h in s.columns))
    for b in a.batches:
        g = [t for t in trials if t["batch"] == b]
        m = lambda k: st.mean(t[k] for t in g)
        tpj = [t["decode_tpj"] for t in g]
        pre = f"{m('prefill_tpj'):8.1f}" if g[0]["prefill_tpj"] else "       -"
        print(f"{b:5d} {m('decode_tps'):10.1f} {m('decode_w'):6.1f} {m('decode_tpj'):8.2f} "
              f"{min(tpj):6.2f}-{max(tpj):<6.2f} {m('prefill_tps'):10.0f} {pre} "
              + " ".join(f"{m(k):6.1f}" for k, _ in s.columns))

    out = a.out or f"reports/experiments/batch_energy_{time.strftime('%Y%m%d_%H%M%S')}.json"
    with open(out, "w") as f:
        json.dump(dict(model=os.path.basename(a.model), n_prompt=N_PROMPT, n_gen=N_GEN,
                       **s.info(), idle_w=idle_w,
                       order=order, row_gap_s=[min(gaps), max(gaps)], trials=trials), f, indent=2)
    print("wrote", out)


if __name__ == "__main__":
    main()
