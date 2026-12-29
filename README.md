# Qwen4-35B-A3B — heterogeneous GPU matrix

Controlled A/B benchmark battery + verdict memos comparing six quantization variants of
**Qwen4-35B-A3B** across heterogeneous GPU combinations on a two-slot AM4 workstation
(MSI MPG X570S EDGE MAX WIFI, Ryzen 9 5900X), including a **modded 22 GB RTX 2080 Ti**
([origin video: *I Bought Another RAM Modded GPU From Aliexpress*](https://www.youtube.com/watch?v=_E6DfQa-nAY))
and a Secure-Boot/MOK `turing_unlock` kernel-module A/B.

Seven full battery runs (2026-12-28 → 2026-12-29), six arms each, 54-prompt quality
suite + three perf scenarios, engine pinned to Strata 0.1.94 throughout.

## The rig

![The rig during the matrix runs](assets/rig.jpg)

*The rig during the matrix runs — the lip balm wedged between the cards is a thermal
shim born of necessity; it has since been replaced with a more suitable material.*

Photo © Braming — licensed CC BY 4.0.

## Verdicts at a glance (single-stream decode, tok/s)

| # | Verdict |
|---|---|
| V1 | Helper VRAM dominates: swapping the *helper* 11G→22G moves dASLab +10.6% / strata-balanced +11.9%; promoting the 22G to *leader* adds only +1.6–3.8% |
| V2 | Helper-card effect: a 5060 Ti→11G partner swap costs dASLab **−18.2%** (expert cache spills onto the narrow, busy helper — no throttling); strata-compact *gains* +3.1% |
| V3 | `turing_unlock` is **throughput-neutral** (±1% single-card A/B, ±3% dual) — a capability unlock (FP16 tensor cores), not a speed unlock |
| V4 | Equalized-pins dASLab-vs-unsloth: unsloth UD-IQ3_XXS leads **+31–66%** at 3.25-bit depending on topology; **dead tie at 4-bit** (±2%) |
| V5 | Single-22G viability is mixed: dASLab +13.0% (helper tax gone) but unsloth-q4ks −15.3% (PLE-footprint bound); dual wins for the production model |
| V6 | Production topology: 22G-led dual validated (production model posts matrix-best numbers there) |
| V7 | Per-arm bests: dASLab 115.9 (2b) · unsloth **156.2 (3b)** · daslab-q4 112.3 (2b) · unsloth-q4ks 110.4 (2b) · balanced 125.7 (2b) · compact **134.5 (3b)** |

Even with 16 added harder-prompt discriminators, the 54-prompt suite stays near-saturated
across this band — **speed and placement discriminate, not quality** (see memo §2).

## Layout

```
memos/2026-12-29-22g-card-matrix-verdicts.md   full verdict memo (configs, tables, V1–V7,
                                               methodology, limitations, attribution)
kit/run_battery.py                             battery driver (arms, pins, perf scenarios)
kit/quality_suite.py + kit/prompts.json        54-prompt deterministic quality suite
kit/phase1_gate.sh                             pre-install GPU gate (memtest, links, roles)
kit/pty_run.py                                 PTY wrapper for long-running serves
kit/window-config3b.sh, kit/window-single22g.sh  operator-run window examples (PRESET "(3)")
kit/README.md                                  kit usage + pinned parameters
```

## Methodology (short form)

- Deterministic scoring: temp 0.0, explicit `reasoning_effort=high`, max_tokens 8192, no
  LLM judge; fresh server per arm; preflight refuses occupied ports / GPU processes.
- Pins recorded in every manifest: `ple=q4`, `kv_resident=16384`, `max_context=204800`;
  kit sha256 per run.
- Roles are **slot-tied** (`gpu_roles={"0":"helper","1":"main"}`, `gpu_order="as_given"`)
  so physical placement decides the leader — identical kit across all configs.
- Unlock attribution via cmdline arg + dmesg lines (never `lsmod` alone).
- Hardware: 2 slots max; direct Gen3 x16 + bridge-chain Gen3 x4; P2P unsupported (PHB);
  PSU 1000 W, worst case ≈ 850–880 W within spec, no throttling (65 °C).

## Arms & attribution

| Arm | Model | Builder |
|---|---|---|
| daslab | `qwen4-35b-a3b-gsq-rco-iq3_xxs` | ISTA-DASLab GSQ-RCO (`hf:ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`) |
| daslab-q4 | `qwen4-35b-a3b-gsq-rco-q4_k_s` | ISTA-DASLab GSQ-RCO Q4_K_S |
| unsloth | `qwen4-35b-a3b-ud-iq3_xxs` | unsloth UD IQ3_XXS |
| unsloth-q4ks | `qwen4-35b-a3b-custom-ud-q4-k-s` | unsloth UD Q4_K_S (custom build) |
| strata-balanced | `qwen4-35b-a3b-balanced` | Strata QAT tier (4.85 bpw) |
| strata-compact | `qwen4-35b-a3b-compact` | Strata QAT floor tier |

Model weights are **not** redistributed — each builder's own artefacts.

## Disclaimer

n=6 per scenario, single host, single engine version (0.1.94 pin), two-slot motherboard.
Results are stack-specific: do not extrapolate across engines, drivers or hardware without
re-running. Raw run dirs are not redistributed; JSON summaries available on request.

## License

MIT — see [LICENSE](LICENSE).