#!/usr/bin/env bash
# config-3b serving window: BOTH 2080 Ti cards UNLOCKED (11G bridge-chain +
# 22G direct; slot-tied pinning still yields the 22G-led topology — no kit change).
# This is the last matrix leg: 3a-vs-3b = locked-vs-unlocked A/B on the all-Turing stack.
# Prereqs (operator side):
#   1. rebooted on the dual-target boot arg (agent-restored prep, verified 2026-12-28)
#   2. dmesg shows "turing_unlock: unlocked" for BOTH cards — dual-target unlock is
#      UNTESTED; on any "unlock failed (N)" capture the dmesg and report BEFORE the battery
#   3. Phase 1 gate green in THIS boot (bash ~/llm-bench/phase1_gate.sh — gate v5
#      finds the 22G by size 22528 MiB / bus 2D:00.0, unambiguous with two TU102s)
# The battery's exit code is preserved as this script's exit code; the strata
# restart is attempted even if the battery fails.
set -u
cd ~/llm-bench
mkdir -p logs
LOG="logs/window-config3b-$(date -u +%Y%m%dT%H%M%SZ).log"
exec > >(tee -a "$LOG") 2>&1
echo "=== config-3b window start $(date -Is) ==="

# Production restart target:
#   "UD-IQ3_XXS 256K (3)"  — 22G-led preset (operator retune 2026-12-28, +8% est) [default]
#   "UD-IQ3_XXS 256K (2)"  — old 11G-led-on-3a-hardware preset (do not use)
# Override: PRESET="..." bash window-config3b.sh
PRESET=${PRESET:-"UD-IQ3_XXS 256K (3)"}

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

echo "--- [3/4] battery: all arms, single+server+offline (~21-25 min) ---"
BATTERY_RC=0
python3 run_battery.py --arms all --perf-scenarios single,server,offline || BATTERY_RC=$?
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
echo "=== window done $(date -Is) battery_rc=$BATTERY_RC ready=$READY ==="
exit $BATTERY_RC