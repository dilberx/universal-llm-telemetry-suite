"""Tokens per joule against concurrency on one NVIDIA GPU, prefill and decode apart.

The telemetry suite measures one stream at a time and divides decode tokens/s by
power averaged over the whole process, model load included. This drives llama.cpp's
`llama-batched-bench` instead and charges each phase only for the energy it used,
by integrating NVML's instantaneous board power, sampled about every 20 ms.

The NVML total-energy counter would be simpler but is not usable here: under WSL2
with driver 617.42 it advanced at about 145 W while both the average and the
instantaneous power readings showed about 330 W. The counter's own rate is stored
with each trial so the discrepancy stays visible.

Each result row is printed when its decode phase ends and carries the prefill and
decode durations, so the two windows are placed backwards from the row's arrival.

Limits: batched-bench feeds tokens without sampling or request churn, so this is a
steady-state upper bound on serving throughput. Energy is for the GPU board only.

Run: python -m src.experiments.exp_batch_energy --bench <llama-batched-bench> --model <gguf>
"""

from __future__ import annotations

import argparse
import json
import os
import statistics as st
import subprocess
import threading
import time
from bisect import bisect_left

import pynvml

BATCHES = (1, 2, 4, 8, 16, 32, 64, 128)
N_PROMPT, N_GEN = 128, 256
NVML_FI_DEV_POWER_INSTANT = 186
MIN_WINDOW_S = 1.0       # shorter windows are too few power updates to trust


class EnergySampler:
    """Timestamped board power, integrated to cumulative joules (trapezoid)."""

    def __init__(self, index: int = 0):
        pynvml.nvmlInit()
        self.h = pynvml.nvmlDeviceGetHandleByIndex(index)
        self.t, self.e, self.counter, self.clock, self.temp = [], [], [], [], []
        self._w = self._power()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _power(self) -> float:
        v = pynvml.nvmlDeviceGetFieldValues(self.h, [NVML_FI_DEV_POWER_INSTANT])[0]
        if v.nvmlReturn != 0:
            raise RuntimeError("instantaneous power is not available on this GPU")
        return v.value.uiVal / 1000.0

    def _run(self):
        while not self._stop.is_set():
            w, now = self._power(), time.perf_counter()
            self.e.append(self.e[-1] + (w + self._w) / 2 * (now - self.t[-1]) if self.t else 0.0)
            self._w = w
            self.t.append(now)
            self.counter.append(pynvml.nvmlDeviceGetTotalEnergyConsumption(self.h) / 1000.0)
            self.clock.append(pynvml.nvmlDeviceGetClockInfo(self.h, pynvml.NVML_CLOCK_SM))
            self.temp.append(pynvml.nvmlDeviceGetTemperature(self.h, pynvml.NVML_TEMPERATURE_GPU))
            self._stop.wait(0.02)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join()

    def at(self, t: float) -> float:
        i = min(max(bisect_left(self.t, t), 1), len(self.t) - 1)
        t0, t1, e0, e1 = self.t[i - 1], self.t[i], self.e[i - 1], self.e[i]
        return e0 + (e1 - e0) * (t - t0) / (t1 - t0)

    def joules(self, start: float, end: float) -> float:
        return self.at(end) - self.at(start)

    def counter_w(self, start: float, end: float) -> float:
        a, b = bisect_left(self.t, start), bisect_left(self.t, end) - 1
        return (self.counter[b] - self.counter[a]) / (self.t[b] - self.t[a])

    def mean(self, series: list, start: float, end: float) -> float:
        a, b = bisect_left(self.t, start), bisect_left(self.t, end)
        return st.mean(series[a:b] or [series[min(a, len(series) - 1)]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--batches", type=int, nargs="+", default=list(BATCHES))
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    order = []
    for r in range(a.repeats):       # alternate direction so heat is not confounded with batch
        order += a.batches if r % 2 == 0 else a.batches[::-1]
    cmd = [a.bench, "-m", a.model, "-ngl", "99", "-fa", "on",
           "-c", str(max(a.batches) * (N_PROMPT + N_GEN)), "-b", "2048", "-ub", "512",
           "-npp", str(N_PROMPT), "-ntg", str(N_GEN), "-npl", ",".join(map(str, order)),
           "--output-format", "jsonl"]

    rows, tail = [], []
    with EnergySampler() as s:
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
            counter_w=s.counter_w(mid, end),
            clock_mhz=s.mean(s.clock, mid, end), temp_c=s.mean(s.temp, mid, end)))

    # Rows must not overlap: a late or buffered line would misplace its window.
    gaps = [rows[i][0] - rows[i - 1][0] - rows[i][1]["t_pp"] - rows[i][1]["t_tg"]
            for i in range(1, len(rows))]

    print(f"idle {idle_w:.1f} W; gap between rows {min(gaps):.3f} to {max(gaps):.3f} s")
    print(f"{'batch':>5} {'dec tok/s':>10} {'W':>6} {'dec T/J':>8} {'min-max':>13} "
          f"{'pre tok/s':>10} {'pre T/J':>8} {'MHz':>6} {'C':>4}")
    for b in a.batches:
        g = [t for t in trials if t["batch"] == b]
        m = lambda k: st.mean(t[k] for t in g)
        tpj = [t["decode_tpj"] for t in g]
        pre = f"{m('prefill_tpj'):8.1f}" if g[0]["prefill_tpj"] else "       -"
        print(f"{b:5d} {m('decode_tps'):10.1f} {m('decode_w'):6.1f} {m('decode_tpj'):8.2f} "
              f"{min(tpj):6.2f}-{max(tpj):<6.2f} {m('prefill_tps'):10.0f} {pre} "
              f"{m('clock_mhz'):6.0f} {m('temp_c'):4.0f}")

    out = a.out or f"reports/experiments/batch_energy_{time.strftime('%Y%m%d_%H%M%S')}.json"
    with open(out, "w") as f:
        json.dump(dict(model=os.path.basename(a.model), n_prompt=N_PROMPT, n_gen=N_GEN,
                       gpu=str(pynvml.nvmlDeviceGetName(s.h)), idle_w=idle_w,
                       power_limit_w=pynvml.nvmlDeviceGetEnforcedPowerLimit(s.h) / 1000,
                       order=order, row_gap_s=[min(gaps), max(gaps)], trials=trials), f, indent=2)
    print("wrote", out)


if __name__ == "__main__":
    main()
