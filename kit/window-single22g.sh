#!/usr/bin/env bash
# single-22G window (EXTRA ARTIFACT - not part of the pinned dual-card matrix):
# full battery pinned to the 22G card ALONE (--gpu-mode single --single-gpu-bus
# 0000:2d:00.0). Purpose: 22G-specific performance stats (shareable) + a
# locked-vs-unlocked A/B around the unlock reboot. Run it TWICE with identical
# pins: locked (before the unlock reboot) and unlocked (after config 3b).
# If the engine OOMs at the pinned --max-context 204800 on one card, lower it
# for BOTH runs (EXTRA_ARGS="--max-context 131072") - pins must match across
# the A/B. Expect ~35-50 min (6 arms x quality+perf on one card).
# The battery's exit code is preserved; the strata restart is attempted even
# if the battery fails.
set -u
cd ~/llm-bench
mkdir -p logs
LOG="logs/window-single22g-$(date -u +%Y%m%dT%H%M%SZ).log"
exec > >(tee -a "$LOG") 2>&1
echo "=== single-22G window start $(date -Is) ==="

# Production restart target (dual-GPU preset - hardware is dual regardless):
PRESET=${PRESET:-"UD-IQ3_XXS 256K (3)"}
# Battery extra args, e.g. EXTRA_ARGS="--max-context 131072"
EXTRA_ARGS=${EXTRA_ARGS:-}

echo "--- [1/4] stopping strata launch ---"
strata launch --stop || echo "!! stop reported an error (continuing; battery preflight is the authority)"

echo "--- waiting for :8080 to free (up to 2 min) ---"
for i in $(seq 1 24); do
  if ! curl -sf -m 2 http://127.0.0.1:8080/v1/models >/dev/null 2>&1; then
    echo "port 8080 free (probe $i)"; break
  fi
  sleep 5
done

echo "--- [2/4] GPU state before battery ---"
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader || true

echo "--- [3/4] battery: all arms, single-GPU on the 22G (~35-50 min) ---"
BATTERY_RC=0
python3 run_battery.py --arms all --perf-scenarios single,server,offline \
  --gpu-mode single --single-gpu-bus 0000:2d:00.0 $EXTRA_ARGS || BATTERY_RC=$?
echo "battery rc=$BATTERY_RC"

echo "--- [4/4] restarting strata (preset: $PRESET) ---"
strata launch --preset "$PRESET" --no-tui || echo "!! restart failed - run manually: strata launch --preset \"$PRESET\" --no-tui"

echo "--- verifying endpoint (up to ~5 min) ---"
READY=0
for i in $(seq 1 60); do
  if curl -sf -m 3 http://127.0.0.1:8080/v1/models >/dev/null 2>&1; then
    echo "strata ready (probe $i)"; READY=1; break
  fi
  sleep 5
done
[ "$READY" = 1 ] || echo "!! endpoint NOT ready after 5 min - check manually"
curl -s -m 5 http://127.0.0.1:8080/v1/models | head -c 300; echo
echo "=== single-22G window done $(date -Is) battery_rc=$BATTERY_RC ready=$READY ==="
exit $BATTERY_RC
