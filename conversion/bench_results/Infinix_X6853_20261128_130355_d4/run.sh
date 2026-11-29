#!/system/bin/sh
D=/data/local/tmp/cnic_d4; PKG=edu.fast.cnicedge; PS=/sys/class/power_supply/battery; IDLE=$1; APP=$2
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
am start -n $PKG/.MainActivity
mark app_start; run_for $APP app; mark app_end
am force-stop $PKG; kill $LP
mark done; touch $D/done
