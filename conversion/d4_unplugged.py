"""D4 on one phone, unplugged: NFR5 sustained frame rate over a 10-minute live session, energy (battery current x
voltage, proposal §6.5) and peak app memory (NFR3).

A charging phone hides the battery drain, so the run happens with the USB cable out: a shell script pushed to the
phone waits until the battery reports Discharging, records an idle baseline (home screen, screen kept on), then runs
the app live for --app seconds with app defaults (8 threads, no throttling), sampling battery power, temperature,
CPU clocks and app memory once a second; logcat goes to a file on the phone. Plug the cable back in after the app
has closed (home screen again); the script then pulls and analyses everything.

usage (repo root):  python conversion/d4_unplugged.py [--idle 60] [--app 600]
                    python conversion/d4_unplugged.py --analyze conversion/bench_results/<run_dir>
needs: adb, the APK installed, phone charged (>= 50 %), on a stand facing a plain scene with no card in view
writes: conversion/d4_report.json (merged with earlier runs), raw files in conversion/bench_results/<device>_<time>_d4/
"""
import argparse
import json
import os
import re
import statistics as st
import subprocess
import sys
import time

from dq3_live import ADB, HERE, LINE, PKG, sh, stats, timings

REMOTE = "/data/local/tmp/cnic_d4"
PS = "/sys/class/power_supply/battery"
SCRIPT = r"""#!/system/bin/sh
D=__REMOTE__; PKG=__PKG__; PS=__PS__; IDLE=$1; APP=$2
S=$D/samples.txt
: > $S; rm -f $D/done $D/live.log
mark() { echo "# $(date +%s) $*" >> $S; }
sample() {  # epoch status current voltage temp capacity charge_counter cpu0_khz cpu7_khz [VmHWM/VmRSS of the app]
  pid=$(pidof $PKG)
  mem=""; [ -n "$pid" ] && mem=$(grep -E '^(VmRSS|VmHWM)' /proc/$pid/status | tr -s ' \t\n' ' ')
  echo "$(date +%s) $(cat $PS/status) $(cat $PS/current_now 2>/dev/null || echo -) $(cat $PS/voltage_now 2>/dev/null || echo -)" \
       "$(cat $PS/temp) $(cat $PS/capacity) $(cat $PS/charge_counter 2>/dev/null || echo -)" \
       "$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq) $(cat /sys/devices/system/cpu/cpu7/cpufreq/scaling_cur_freq) $mem" >> $S
}
# Stay awake only holds while charging: outside the app phase (which keeps the screen on itself) an injected Shift
# key every ~10 s counts as user activity, and wakefulness is logged to prove the screen never slept.
poke() { [ "$1" != app ] && input keyevent KEYCODE_SHIFT_LEFT; mark wake $(dumpsys power | grep -m1 -o 'mWakefulness=[A-Za-z]*'); }
run_for() {
  end=$(( $(date +%s) + $1 )); n=0
  while [ $(date +%s) -lt $end ]; do
    sample; n=$((n + 1)); [ $((n % 10)) -eq 0 ] && poke $2; sleep 1
  done
}
mark start
i=0
while [ "$(cat $PS/status)" != Discharging ]; do
  i=$((i + 1)); [ $((i % 10)) -eq 0 ] && poke wait
  [ $i -gt 180 ] && { mark abort never unplugged; touch $D/done; exit 1; }
  sleep 1
done
mark unplugged
am force-stop $PKG; input keyevent KEYCODE_HOME
run_for 20 settle
mark idle_start; run_for $IDLE idle; mark idle_end
logcat -c; logcat -v epoch -s CNICEdge:I > $D/live.log 2>&1 &
LP=$!
am start -n $PKG/.MainActivity --ez camera true
mark app_start; run_for $APP app; mark app_end
am force-stop $PKG; kill $LP
mark done; touch $D/done
"""


def adb_state():
    return subprocess.run([ADB, "get-state"], capture_output=True, text=True).stdout.strip()


def start(idle, app, outdir):
    for f in ("status", "capacity", "temp"):
        if not sh(f"cat {PS}/{f}"):
            sys.exit(f"{PS}/{f} is not readable on this phone")
    if not sh(f"cat {PS}/current_now") and not sh(f"cat {PS}/charge_counter"):
        sys.exit("neither current_now nor charge_counter is readable: no energy measurement possible")
    cap = int(sh(f"cat {PS}/capacity"))
    if cap < 50:
        sys.exit(f"battery at {cap} %: charge to >= 50 % first (low battery throttles the CPU)")
    local = os.path.join(outdir, "run.sh")
    with open(local, "w", newline="\n") as f:
        f.write(SCRIPT.replace("__REMOTE__", REMOTE).replace("__PKG__", PKG).replace("__PS__", PS))
    sh(f"mkdir -p {REMOTE}")
    subprocess.run([ADB, "push", local, f"{REMOTE}/run.sh"], check=True, capture_output=True)
    detach = "setsid nohup" if sh("command -v setsid") else "nohup"  # must survive the cable being pulled
    sh(f"{detach} sh {REMOTE}/run.sh {idle} {app} > /dev/null 2>&1 < /dev/null &")
    print(f"started on the phone (battery {cap} %). UNPLUG THE USB CABLE NOW (within 3 min), put the phone on its stand "
          f"facing a plain scene with no card, and don't touch it. The app opens ~{20 + idle} s after unplugging and "
          f"runs {app // 60} min; plug the cable back in once it has closed (home screen again).", flush=True)


def wait_and_pull(outdir, timeout_s):
    t0 = time.time()
    while adb_state() == "device":  # still plugged in
        if time.time() - t0 > 200:
            sys.exit("the phone never disconnected: unplug the cable, or check the run with --analyze after pulling")
        time.sleep(2)
    print("unplugged; waiting for the cable to come back...", flush=True)
    while True:
        if time.time() - t0 > timeout_s:
            sys.exit("timed out waiting for the phone to be plugged back in")
        if adb_state() == "device" and sh(f"ls {REMOTE}/done"):
            break
        time.sleep(5)
    for f in ("samples.txt", "live.log"):
        subprocess.run([ADB, "pull", f"{REMOTE}/{f}", os.path.join(outdir, f)], check=True, capture_output=True)


def analyze(outdir):
    marks, wake, rows = {}, [], []
    for line in open(os.path.join(outdir, "samples.txt"), encoding="utf8", errors="replace"):
        p = line.split()
        if line.startswith("#"):
            if p[2] == "wake":
                wake.append((int(p[1]), p[3] if len(p) > 3 else "?"))
            else:
                marks.setdefault(p[2], int(p[1]))
            continue
        mem = dict(re.findall(r"(VmHWM|VmRSS): (\d+)", line))
        num = lambda s: float(s) if s not in ("-", "") else None  # noqa: E731
        rows.append({"t": int(p[0]), "status": p[1], "i": num(p[2]), "v": num(p[3]), "temp": int(p[4]) / 10,
                     "cap": int(p[5]), "cc": num(p[6]), "f_little": int(p[7]), "f_big": int(p[8]),
                     "hwm": int(mem["VmHWM"]) / 1024 if "VmHWM" in mem else None,
                     "rss": int(mem["VmRSS"]) / 1024 if "VmRSS" in mem else None})
    if "app_end" not in marks:
        sys.exit(f"the run did not finish: marks {marks}")
    idle = [r for r in rows if marks["idle_start"] + 10 <= r["t"] <= marks["idle_end"]]
    app = [r for r in rows if marks["app_start"] + 30 <= r["t"] <= marks["app_end"]]  # skip model load + warm-up
    problems = [f"{name}: {sum(r['status'] != 'Discharging' for r in w)} samples not Discharging (cable in?)"
                for name, w in (("idle", idle), ("app", app)) if any(r["status"] != "Discharging" for r in w)]
    problems += [f"screen not awake at {t}: {s}" for t, s in wake if marks["idle_start"] <= t <= marks["app_end"]
                 and s != "mWakefulness=Awake"]

    # Units differ by vendor: voltage in uV or mV, current in uA or mA, sign of discharge either way.
    def scale(vals, big):
        m = st.median(abs(x) for x in vals)
        return 1e6 if m > big else 1e3
    power = None
    if all(r["i"] is not None and r["v"] is not None for r in idle + app):
        si, sv = scale([r["i"] for r in idle + app], 1e4), scale([r["v"] for r in idle + app], 1e5)
        watts = lambda w: st.mean(abs(r["i"]) / si * r["v"] / sv for r in w)  # noqa: E731
        power = {"idle_w": round(watts(idle), 3), "app_w": round(watts(app), 3), "source": "current_now x voltage_now"}
    elif all(r["cc"] is not None for r in idle + app):  # fallback: charge counter (uAh) drop x mean voltage
        def cc_watts(w):
            v = st.mean(r["v"] for r in w) / (1e6 if w[0]["v"] > 1e5 else 1e3) if w[0]["v"] is not None else 3.85
            return (w[0]["cc"] - w[-1]["cc"]) / 1e6 * v * 3600 / (w[-1]["t"] - w[0]["t"])
        power = {"idle_w": round(cc_watts(idle), 3), "app_w": round(cc_watts(app), 3), "source": "charge_counter"}

    frames = []
    for line in open(os.path.join(outdir, "live.log"), encoding="utf8", errors="replace"):
        m = LINE.match(line)
        if m and marks["app_start"] + 10 <= float(m.group(1)) <= marks["app_end"]:
            frames.append({"t": float(m.group(1)), "live": float(m.group(3)), **timings(m.group(6))})
    if len(frames) < 100:
        sys.exit(f"only {len(frames)} frames logged (see {outdir}/live.log)")
    t_first = frames[0]["t"]
    minutes = []
    for k in range(int((frames[-1]["t"] - t_first) // 60)):  # full minutes only
        fm = [f for f in frames if t_first + 60 * k <= f["t"] < t_first + 60 * (k + 1)]
        sm = [r for r in rows if t_first + 60 * k <= r["t"] < t_first + 60 * (k + 1)]
        if not fm:  # the app stalled for a whole minute
            minutes.append({"minute": k + 1, "fps": 0.0, "live_p95": None, "stage0_p50": None})
            continue
        minutes.append({"minute": k + 1, "fps": round(len(fm) / 60, 2), "live_p95": stats([f["live"] for f in fm])["p95"],
                        "stage0_p50": stats([f["stage0_infer"] for f in fm])["p50"],
                        "battery_temp_c": max(r["temp"] for r in sm) if sm else None,
                        "big_core_mhz_mean": round(st.mean(r["f_big"] for r in sm) / 1000) if sm else None})
    fps_app = round((len(frames) - 1) / (frames[-1]["t"] - t_first), 2)
    res = {"frames": len(frames), "eval_fps": fps_app, "minutes": minutes,
           "nfr5_fps_ratio_last_vs_first_min": round(minutes[-1]["fps"] / minutes[0]["fps"], 3),
           "live": stats([f["live"] for f in frames]), "stage0_infer": stats([f["stage0_infer"] for f in frames]),
           "battery_pct": [app[0]["cap"], app[-1]["cap"]], "battery_temp_c": [app[0]["temp"], max(r["temp"] for r in app)],
           "memory_mb": {"peak_rss": max((round(r["hwm"], 1) for r in app if r["hwm"]), default=None),
                         "rss_max": max((round(r["rss"], 1) for r in app if r["rss"]), default=None)},
           "problems": problems}
    if power:
        net = power["app_w"] - power["idle_w"]
        power.update({"net_w": round(net, 3), "net_mj_per_frame": round(1000 * net / fps_app, 1),
                      "app_mj_per_frame": round(1000 * power["app_w"] / fps_app, 1)})
        res["power"] = power
    return res


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--idle", type=int, default=60)
    ap.add_argument("--app", type=int, default=600)
    ap.add_argument("--analyze", help="re-analyse an already pulled run directory")
    a = ap.parse_args()
    if a.analyze:
        outdir, device = a.analyze, os.path.basename(os.path.normpath(a.analyze)).split("_20")[0]
    else:
        if adb_state() != "device":
            sys.exit("no authorised device: enable USB debugging and check 'adb devices'")
        device = sh("getprop ro.product.model").replace(" ", "_")
        outdir = os.path.join(HERE, "bench_results", f"{device}_{time.strftime('%Y%m%d_%H%M%S')}_d4")
        os.makedirs(outdir)
        start(a.idle, a.app, outdir)
        wait_and_pull(outdir, timeout_s=200 + 20 + a.idle + a.app + 1800)
    r = analyze(outdir)
    r.update({"device": device, "idle_s": a.idle, "app_s": a.app, "logs": os.path.relpath(outdir, HERE)})
    report_path = os.path.join(HERE, "d4_report.json")
    report = json.load(open(report_path)) if os.path.exists(report_path) else {"runs": []}
    report["runs"].append(r)
    json.dump(report, open(report_path, "w"), indent=1)
    print(f"{'min':>4}{'fps':>6}{'live p95':>10}{'stage0 p50':>12}{'temp C':>8}{'big MHz':>9}")
    for m in r["minutes"]:
        print(f"{m['minute']:>4}{m['fps']:>6}{str(m['live_p95']):>10}{str(m['stage0_p50']):>12}"
              f"{str(m.get('battery_temp_c')):>8}{str(m.get('big_core_mhz_mean')):>9}")
    print(f"NFR5 fps ratio (last/first minute) {r['nfr5_fps_ratio_last_vs_first_min']} (target >= 0.70); memory {r['memory_mb']} MB "
          f"(NFR3 <= 400); power {r.get('power')}; battery {r['battery_pct']} %")
    for p in r["problems"]:
        print("PROBLEM:", p)
    print(f"-> {report_path}")


if __name__ == "__main__":
    main()
