# Battery kit — usage

Controlled A/B battery for Qwen4-35B-A3B quant variants. Designed for a Strata-based
serve stack on Linux with an NVIDIA driver; adaptable to other engines with modest edits.

## Files

| File | Role |
|---|---|
| `run_battery.py` | battery driver: arms, pins, quality suites, perf scenarios, manifests |
| `quality_suite.py` | deterministic 54-prompt quality scorer (loads `prompts.json`) |
| `prompts.json` | the 54 prompts + expected-output fixtures (38 original + 16 harder discriminators) |
| `phase1_gate.sh` | pre-install GPU gate: memtest, PCIe link query, role/topology check |
| `pty_run.py` | PTY wrapper for long-running serve processes |
| `window-config3b.sh`, `window-single22g.sh` | operator-run "window" examples: stop serving → run battery → restart serving (PRESET "(3)" default) |

## Deploy layout

Everything lives in one directory (examples use `~/llm-bench`):

```
~/llm-bench/
  run_battery.py  quality_suite.py  prompts.json
  phase1_gate.sh  pty_run.py  window-*.sh
  out/<UTC-timestamp>/...     # per-run artifacts
```

The Strata install location is read from `STRATA_INSTALL_DIR` (default
`~/.local/share/strata/install`). Set it if your layout differs:

```bash
export STRATA_INSTALL_DIR=/opt/strata/install
```

## Running a battery

```bash
# full matrix battery: all six arms, all three perf scenarios
python3 run_battery.py --arms all --perf-scenarios single,server,offline

# single-GPU mode, card selected by PCI bus (not index)
python3 run_battery.py --arms all --gpu-mode single --single-gpu-bus 0000:2d:00.0

# dry run / plan only
python3 run_battery.py --arms all --plan-only
```

Pinned parameters (recorded in every `manifest.json`): `ple=q4`, `kv_resident=16384`,
`max_context=204800`, quality params `temp=0.0`, `effort=high`, `max_tokens=8192`, no
card sampling. Perf scenarios: `single` (single-stream), `server` (RPS-target with a
100 ms TPOT bound), `offline` (batch aggregate). n=6 per scenario.

## Per-run artifacts

`manifest.json` (pins + kit sha256 + finish time), `plan.json`, `pinned-config.json`,
`presets-effective.json`, and per arm: `engine.log.jsonl`, `nvidia-smi-before/after.txt`,
`perf-{single,server,offline}.json` + console tails, `results.json`; run-level
`summary.json`. Re-score without touching originals with `--rescore`.

## Safety rails (keep them)

- Preflight refuses occupied ports, any GPU process >~500 MiB, and an active preset slot.
- Fresh server per arm; nothing else on the GPUs during a battery.
- Roles are slot-tied: `gpu_roles={"0":"helper","1":"main"}` + `gpu_order="as_given"`.
  Physical placement decides the leader — change hardware, not the kit.
- If you toggle kernel-level unlocks (e.g. a Turing FP16 unlock module), attribute state
  via the boot cmdline + driver dmesg lines, never via module presence alone.

## Window examples

`window-config3b.sh` / `window-single22g.sh` show the operator-managed flow: the serving
stack is stopped, the battery runs to completion, serving is restarted with the chosen
preset (default `"(3)"` = 22G-led dual). Adapt paths and preset names to your stack.