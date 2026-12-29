#!/usr/bin/env bash
# =============================================================================
# Phase 1 gate — 22G card validation.
# RUN AFTER THE HARDWARE SWAP, BEFORE STARTING STRATA (exclusive GPU window;
# the agent is dark during this window because inference rides :8080).
#
# Usage:  bash ~/llm-bench/phase1_gate.sh
#         SWEEP_SECS=1200 bash ~/llm-bench/phase1_gate.sh   (longer sweep)
#
# Checks (artifacts under ~/llm-bench/out/phase1-gate-<UTC>/):
#   [0] preflight — Strata / GPU compute processes must be down
#   [1] enumeration — a device reporting >= 21000 MiB (22 GB class) is visible
#   [2] dmesg — Xid / uncorrectable-AER / NVRM-error scan
#   [3] link + topo — negotiated PCIe Gen/width per card, nvidia-smi topo -m
#   [4] exclusive memtest_vulkan sweep on the 22G card via a pty (pty_run.py,
#       because the menu only renders on a real TTY): the device is
#       auto-selected by bus match the moment the menu renders; run >= 6 min,
#       Ctrl+C. Session recorded to memtest-22g.log; the script verifies
#       afterwards which bus was actually tested.
#   [5] SUMMARY.txt — per-check verdict + go/no-go
#
# After: if GREEN -> strata launch --preset "UD-IQ3_XXS 256K" --no-tui
#        then message the agent; it reads the artifacts for the verdict.
# =============================================================================
set -u
SWEEP_SECS=${SWEEP_SECS:-600}
TOOLS=$HOME/llm-bench/tools/memtest_vulkan
OUT=$HOME/llm-bench/out/phase1-gate-$(date -u +%Y%m%d-%H%M%S)
mkdir -p "$OUT"
echo "Phase 1 gate — artifacts -> $OUT"

# --- [0] preflight: exclusive GPU window ------------------------------------
if pgrep -f 'strata --serve|serve\.server|strata-vision' >/dev/null 2>&1; then
  echo "FATAL [0]: Strata processes are running — stop them first (strata launch --stop)."
  exit 1
fi
BIG=$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader,nounits 2>/dev/null \
      | awk -F', ' '$3+0 > 500 {print}' )
if [ -n "$BIG" ]; then
  echo "FATAL [0]: GPU compute processes hold >500 MiB:"
  echo "$BIG"
  exit 1
fi
echo "[0] preflight OK — no Strata, no >500 MiB compute apps"

# --- [1] enumeration: the 22G card must show at ~22 GB ----------------------
{
  echo "=== nvidia-smi enumeration ==="
  nvidia-smi --query-gpu=index,name,pci.bus_id,memory.total,memory.used,driver_version --format=csv
  echo
  echo "=== lspci VGA/3D ==="
  lspci -nn | grep -i -e vga -e '3D controller'
} > "$OUT/enumeration.txt" 2>&1
cat "$OUT/enumeration.txt"

RAW22=$(nvidia-smi --query-gpu=pci.bus_id,memory.total --format=csv,noheader,nounits 2>/dev/null \
        | awk -F', ' '$2+0 >= 21000 {print $1; exit}')
if [ -z "$RAW22" ]; then
  {
    echo "GATE: RED [1] — no device reporting >= 21000 MiB; 22G NOT visible at 22 GB class."
    echo "If it reports 11264 MiB the mod/driver did not take. Do NOT start Strata."
    echo "artifacts: $OUT"
  } | tee "$OUT/SUMMARY.txt"
  exit 1
fi
# PCI domain can be 4 or 8 hex digits (nvidia-smi prints 00000000:) — match any length
MBUS=$(echo "$RAW22" | sed -E 's/^[0-9A-Fa-f]+:([0-9A-Fa-f]{2}):([0-9A-Fa-f]{2})\.[0-9]/0x\1:\2/')
echo "[1] OK — 22G at $RAW22 (memtest bus form: $MBUS)"

# --- [2] dmesg scan ----------------------------------------------------------
dmesg 2>/dev/null | grep -i -e xid -e uncorrectable -e 'NVRM.*error' > "$OUT/dmesg-errors.txt" || true
DMESG_HITS=$(wc -l < "$OUT/dmesg-errors.txt" | tr -d ' ')
dmesg 2>/dev/null | grep -i -e nvrm -e pcie -e aer | tail -40 > "$OUT/dmesg-context.txt"
echo "[2] dmesg: $DMESG_HITS Xid/uncorrectable/error hits (detail: dmesg-errors.txt)"

# --- [3] link + topo ---------------------------------------------------------
{
  echo "=== PCIe link per GPU ==="
  # gate v5: lspci -vv LnkCap/LnkSta need root (that is why this section was always
  # empty); nvidia-smi link queries work unprivileged.
  nvidia-smi --query-gpu=index,name,pci.bus_id,pcie.link.gen.current,pcie.link.width.current --format=csv,noheader 2>/dev/null | sed 's/^/  /'
  echo
  echo "=== topo ==="
  nvidia-smi topo -m 2>/dev/null
} > "$OUT/link_topo.txt" 2>&1
cat "$OUT/link_topo.txt"

# --- [4] exclusive memtest sweep on the 22G card (interactive selection) -----
echo "[4] memtest sweep (${SWEEP_SECS}s target): the tool will show a device menu."
echo "    The script auto-selects the 22G entry (Bus=$MBUS) the moment it renders —"
echo "    you do not need to type anything. Let it run >= 6 minutes, then Ctrl+C."
echo "    (Session recorded to memtest-22g.log;"
echo "     safety auto-stop at $((SWEEP_SECS + 300))s.)"
echo
nvidia-smi dmon -d 5 -c 360 > "$OUT/thermal.log" 2>&1 &
DMON=$!
# pty_run.py gives memtest a real TTY (like a direct run), records the session,
# auto-selects the 22G device by bus when the menu renders, and forwards
# SIGINT/timeout as ^C so memtest shuts down gracefully.
trap 'echo "[4] SIGINT received — memtest shutting down gracefully"; true' INT
python3 "$HOME/llm-bench/pty_run.py" --timeout $(( SWEEP_SECS + 300 )) \
    --select-by-bus "$MBUS" \
    "$OUT/memtest-22g.log" "$TOOLS"
trap - INT
kill "$DMON" 2>/dev/null; wait "$DMON" 2>/dev/null

# definitive check: which device did the tool actually test?
# (the bus value carries a 0x prefix — take everything up to whitespace, and
#  strip \r from the pty stream first)
TESTED_LINE=$(grep -E '(Testing|test of) [0-9]+: Bus=' "$OUT/memtest-22g.log" 2>/dev/null | head -1 | tr -d '\r')
TESTED_BUS=$(echo "$TESTED_LINE" | grep -o 'Bus=[^[:space:]]*' | head -1 | cut -d= -f2)
if [ -z "$TESTED_BUS" ] || [ "$(echo "$TESTED_BUS" | tr 'A-F' 'a-f')" != "$(echo "$MBUS" | tr 'A-F' 'a-f')" ]; then
  {
    echo "GATE: RED [4] — the sweep did not run on the 22G card."
    echo "  tested: '${TESTED_LINE:-none}'"
    echo "  expected bus: $MBUS (the 22G card)"
    echo "  (check memtest-22g.log — the sweep may not have run on the 22G card)"
    echo "artifacts: $OUT"
  } | tee "$OUT/SUMMARY.txt"
  exit 1
fi

if grep -q 'no any errors, testing PASSed' "$OUT/memtest-22g.log"; then MEMTEST=PASS; else MEMTEST=FAIL; fi
ERRLINES=$(grep -i 'error' "$OUT/memtest-22g.log" 2>/dev/null | grep -v 'no any errors' | wc -l | tr -d ' ')
echo "[4] memtest: $MEMTEST on the 22G card (error-ish lines: $ERRLINES)"

# --- [5] summary --------------------------------------------------------------
{
  echo "=== PHASE 1 GATE SUMMARY ($(date -u +%FT%TZ)) ==="
  echo "[0] preflight   : PASS (exclusive window)"
  echo "[1] enumeration : PASS — 22G at $RAW22"
  if [ "$DMESG_HITS" -eq 0 ]; then
    echo "[2] dmesg       : PASS (0 Xid/uncorrectable hits)"
  else
    echo "[2] dmesg       : REVIEW — $DMESG_HITS hits (dmesg-errors.txt)"
  fi
  echo "[3] link/topo   : captured (link_topo.txt — compare vs expectations)"
  echo "[4] memtest     : $MEMTEST (${SWEEP_SECS}s target, tested $TESTED_BUS, error-ish lines: $ERRLINES)"
  echo "artifacts: $OUT"
  echo
  if [ "$MEMTEST" = "PASS" ] && [ "$DMESG_HITS" -eq 0 ]; then
    echo "GATE: GREEN — safe to start Strata (your preset of choice)."
    echo "Then message the agent — it reads these artifacts for the verdict."
  else
    echo "GATE: RED — do NOT start Strata on top of this; review artifacts first."
  fi
} | tee "$OUT/SUMMARY.txt"