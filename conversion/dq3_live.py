"""DQ3 live-phase measurements of the Android app on a phone (proposal §6.4): per-frame cost breakdown, evaluated
frame rate and CPU load per configuration (LiteRT threads, camera frame size, preview throttling), plus gate
rejection rates and how often glare (the only other model in the live phase) is reached.

The app runs as a user would run it (camera + preview on), launched with its measurement extras. With no card in
view every frame ends NO_CARD, which still pays for frame handling and Stage 0 -- enough to compare threads, frame
size and throttling; point the phone at a fixed scene. Gate costs and rejection rates need a card in front of the
camera: run the `card` config and move a card around (too far, tilted, centred) for the whole window.

usage (repo root):  python conversion/dq3_live.py [--seconds 60] [--warmup 10] [--configs t8 t4 ...]
needs: adb, the debug APK installed (CNIC-Edge-App/), phone unlocked with Stay awake on
writes: conversion/dq3_report.json (merged with earlier runs), raw logs in conversion/bench_results/<device>_<time>_dq3/
"""
import argparse
import json
import os
import re
import statistics as st
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = "edu.fast.cnicedge"
CONFIGS = {  # name -> MainActivity intent extras
    "t8": {"threads": 8}, "t4": {"threads": 4}, "t2": {"threads": 2},
    "t8_1280": {"threads": 8, "analysis_w": 1280, "analysis_h": 960},
    "t4_1280": {"threads": 4, "analysis_w": 1280, "analysis_h": 960},
    "t8_i333": {"threads": 8, "min_interval_ms": 333}, "t4_i333": {"threads": 4, "min_interval_ms": 333},
    "card": {},  # app defaults, with a card in view
}
DEFAULT = ["t8", "t4", "t2", "t8_1280", "t4_1280", "t8_i333", "t4_i333"]
LINE = re.compile(r"^\s*(\d+\.\d+).*frame code=(\S+) live_ms=([\d.]+) to_bgr=([\d.]+) resize=([\d.]+) \{(.*)\} (\d+)x(\d+)")
CAPTURE = re.compile(r"^\s*(\d+\.\d+).*capture final=(\S+) capture_ms=([\d.]+) \{(.*)\}")


def find_adb():
    for c in (os.environ.get("ADB"), os.path.join(os.environ.get("LOCALAPPDATA", ""), "Android", "Sdk", "platform-tools", "adb.exe")):
        if c and os.path.isfile(c):
            return c
    return "adb"


ADB = find_adb()


def sh(cmd):
    return subprocess.run([ADB, "shell", cmd], capture_output=True, text=True).stdout.replace("\r", "").strip()


def cpu_ticks(pid):  # utime + stime of the app process, in clock ticks
    f = sh(f"cat /proc/{pid}/stat").rsplit(")", 1)[-1].split()
    return int(f[11]) + int(f[12])


def battery():
    b = sh("dumpsys battery")
    get = lambda k: int(re.search(rf"{k}: (\d+)", b).group(1))  # noqa: E731
    return get("level"), get("temperature") / 10


def memory(pid):  # MB: resident now, peak resident since start (VmHWM, NFR3), PSS
    status = dict(l.split(":", 1) for l in sh(f"cat /proc/{pid}/status").splitlines() if ":" in l)
    pss = re.search(r"TOTAL PSS:\s+(\d+)", sh(f"dumpsys meminfo {PKG}"))
    return {"rss": round(int(status["VmRSS"].split()[0]) / 1024, 1), "peak_rss": round(int(status["VmHWM"].split()[0]) / 1024, 1),
            "pss": round(int(pss.group(1)) / 1024, 1) if pss else None}


def timings(s):
    return {k: float(v) for k, v in (kv.split("=") for kv in s.split(", ") if "=" in kv)}


def stats(a):
    return {"n": len(a), "p50": round(st.median(a), 1), "p95": round(q(a, 0.95), 1), "mean": round(st.mean(a), 1)}


def q(a, p):
    return sorted(a)[min(len(a) - 1, int(p * len(a)))] if a else None


def run(name, extras, seconds, warmup, outdir):
    sh(f"am force-stop {PKG}")
    subprocess.run([ADB, "logcat", "-c"])
    log = open(os.path.join(outdir, f"{name}.log"), "w", encoding="utf8")
    stream = subprocess.Popen([ADB, "logcat", "-v", "epoch", "-s", "CNICEdge:I", "AndroidRuntime:E"],
                              stdout=log, stderr=subprocess.STDOUT)
    args = " ".join(f"--ei {k} {v}" for k, v in extras.items())
    sh(f"am start -n {PKG}/.MainActivity --ez camera true {args}")  # straight to the camera screen, not the home screen
    pid = None
    for _ in range(30):
        time.sleep(1)
        pid = sh(f"pidof {PKG}") or None
        if pid and "models loaded" in open(log.name, encoding="utf8", errors="replace").read():
            break
    if not pid:
        stream.kill(); log.close()
        sys.exit(f"{name}: the app did not start (see {log.name})")
    time.sleep(warmup)
    bat0, ticks0, t0 = battery(), cpu_ticks(pid), time.time()
    dev_t0 = int(sh("date +%s"))  # device clock, the one logcat's epoch timestamps use
    time.sleep(seconds)
    ticks1, t1, bat1 = cpu_ticks(pid), time.time(), battery()
    dev_t1 = int(sh("date +%s"))
    mem = memory(pid)
    stream.kill(); log.close()
    sh(f"am force-stop {PKG}")

    rows, caps = [], []
    for line in open(log.name, encoding="utf8", errors="replace"):
        m = LINE.match(line)
        if m and dev_t0 <= float(m.group(1)) <= dev_t1:
            rows.append({"t": float(m.group(1)), "code": m.group(2), "live": float(m.group(3)), "to_bgr": float(m.group(4)),
                         "resize": float(m.group(5)), "size": f"{m.group(7)}x{m.group(8)}", **timings(m.group(6))})
        m = CAPTURE.match(line)
        if m and dev_t0 <= float(m.group(1)) <= dev_t1:  # capture phase (final verification, NFR1 <= 500 ms)
            caps.append({"final": m.group(2), "capture": float(m.group(3)), **timings(m.group(4))})
    if len(rows) < 2:
        sys.exit(f"{name}: only {len(rows)} frames logged in the window (see {log.name})")
    col = lambda k: [r[k] for r in rows if k in r]  # noqa: E731
    codes = {}
    for r in rows:
        codes[r["code"]] = codes.get(r["code"], 0) + 1
    res = {"config": name, "extras": extras, "frames": len(rows), "frame_size": sorted({r["size"] for r in rows}),
           "eval_fps": round((len(rows) - 1) / (rows[-1]["t"] - rows[0]["t"]), 2),
           "cpu_cores_busy": round((ticks1 - ticks0) / 100 / (t1 - t0), 2),  # CLK_TCK is 100 on Android
           "battery_pct": [bat0[0], bat1[0]], "battery_temp_c": [bat0[1], bat1[1]],
           "codes_pct": {c: round(100 * n / len(rows), 1) for c, n in sorted(codes.items(), key=lambda x: -x[1])},
           "glare_reached_pct": round(100 * len(col("glare_infer")) / len(rows), 1),
           "model_calls_per_frame": round(1 + len(col("glare_infer")) / len(rows), 3),
           "memory_mb": mem}
    for k in ("live", "to_bgr", "resize", "stage0_pre", "stage0_infer", "stage0_post", "rectify", "lighting", "blur",
              "fft", "glare_pre", "glare_infer", "glare_post"):
        a = col(k)
        if a:
            res[k] = stats(a)
    if caps:
        res["captures"] = {f: sum(c["final"] == f for c in caps) for f in sorted({c["final"] for c in caps})}
        for k in ("capture", "finalize", "ori_infer", "stage1_infer"):
            a = [c[k] for c in caps if k in c]
            if a:
                res[f"capture_{k}" if k != "capture" else "capture_ms"] = stats(a)
    return res


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=int, default=60)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--configs", nargs="*", default=DEFAULT, choices=list(CONFIGS))
    a = ap.parse_args()
    if subprocess.run([ADB, "get-state"], capture_output=True, text=True).stdout.strip() != "device":
        sys.exit("no authorised device: enable USB debugging and check 'adb devices'")
    if "mStayOn=true" not in sh("dumpsys power"):
        sys.exit("turn on Developer options -> Stay awake: a sleeping screen throttles the measurements")
    device = sh("getprop ro.product.model").replace(" ", "_")
    outdir = os.path.join(HERE, "bench_results", f"{device}_{time.strftime('%Y%m%d_%H%M%S')}_dq3")
    os.makedirs(outdir)
    report_path = os.path.join(HERE, "dq3_report.json")
    report = json.load(open(report_path)) if os.path.exists(report_path) else {"device": device, "runs": []}
    print(f"{'config':<9}{'frames':>7}{'fps':>6}{'cores':>6}{'live p50/p95':>14}{'stage0 p50/p95':>16}"
          f"{'to_bgr':>8}{'resize':>8}{'pre':>6}{'post':>6}  battery  codes")
    for name in a.configs:
        r = run(name, CONFIGS[name], a.seconds, a.warmup, outdir)
        r["logs"] = os.path.relpath(outdir, HERE)
        r["device"] = device  # the report holds runs from several phones
        report["runs"].append(r)
        json.dump(report, open(report_path, "w"), indent=1)
        g = lambda k, s="p50": r.get(k, {}).get(s, float("nan"))  # noqa: E731
        print(f"{name:<9}{r['frames']:>7}{r['eval_fps']:>6}{r['cpu_cores_busy']:>6}{g('live'):>7}/{g('live', 'p95'):<6}"
              f"{g('stage0_infer'):>9}/{g('stage0_infer', 'p95'):<6}{g('to_bgr'):>8}{g('resize'):>8}{g('stage0_pre'):>6}"
              f"{g('stage0_post'):>6}  {r['battery_pct'][0]}%->{r['battery_pct'][1]}% {r['battery_temp_c'][1]}C  "
              + " ".join(f"{c}={p}" for c, p in r["codes_pct"].items()))
        print(f"{'':<9}memory MB {r['memory_mb']}" + (f"  captures {r['captures']} capture_ms p50/p95 "
              f"{g('capture_ms')}/{g('capture_ms', 'p95')}" if "captures" in r else ""))
    print(f"-> {report_path}")


if __name__ == "__main__":
    main()
