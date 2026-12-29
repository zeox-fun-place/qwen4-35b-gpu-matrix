# 22G card GPU-combination matrix — verdict memos (2026-12-29)

> Matrix: 7 full battery runs on a dual-GPU test workstation, 2026-12-28 15:52 → 2026-12-29 01:37 (+0100).
> Kit: `run_battery.py` sha256 `0e17d50d012b7bbb…`, `quality_suite.py` sha256
> `73413a5779248ff2…` (identical across all runs). Engine **0.1.94** (control 0.1.96,
> Strata CLI 0.2.44), driver 620.85.02, kernel 7.3.11-300.fc45 — pinned for the whole
> matrix (operator decision: no engine updates until the matrix is done). Quality suite: **54 prompts** (the original 38 +
> 16 harder discriminators added by the operator; every arm ran n=54 in every run).
> Plan + config definitions: the internal run plan (available on request).
> Historical cross-reference (different engine/stack — never mixed): the 2026-12-17 six-arm battery memo (internal).

## 1. Configurations

Hardware: ASUS TUF GAMING B450-PLUS II (**2 cards max** — operator constraint), Ryzen 9
5900X, 62 GiB, PSU AX1000 (worst case ≈ 850–880 W observed within spec, no throttling,
65 °C). Direct CPU slot = Gen3 x16 (~13.1 GB/s probe); bridge-chain slot = Gen3 x4
(~3.4 GB/s). P2P unsupported (topo PHB). The 22 GB card is a modded RTX 2080 Ti
(TU102, DevId 0x1E04, 22528 MiB); the 11G is a stock 2080 Ti (11264 MiB); the 5060 Ti
is 16311 MiB (output connectors faulting — seller claim post-matrix; compute unaffected).

| Config | Cards (slot → role) | Unlock | Run dir (UTC-named) |
|---|---|---|---|
| C1 | 5060 Ti (direct → main) + 2080 Ti 11G (bridge → helper) | locked | `out/20261228-155258` |
| 2a | 5060 Ti (direct → main) + **22G** (bridge → helper) | locked | `out/20261228-183357` |
| 2b | **22G** (direct → main) + 5060 Ti (bridge → helper) — slot swap | locked | `out/20261228-194556` |
| 3a | **22G** (direct → main) + 2080 Ti 11G (bridge → helper) | locked | `out/20261228-213056` |
| 3b | 3a hardware, **both cards unlocked** (MOK-signed `turing_unlock`, dmesg-verified ×2) | unlocked | `out/20261228-235329` |
| single-locked | 22G alone (direct) | locked | `out/20261228-224353` |
| single-unlocked | 22G alone (direct) | unlocked | `out/20261229-001559` |

Roles are **slot-tied** by design: `gpu_roles={"0":"helper","1":"main"}` +
`gpu_order="as_given"` + `gpus_asked=True` — physical placement decides the leader, so
no kit change was needed between configs. All runs: `battery_rc=0`, `ready=1`, every
arm `suite_rc=0` with all three perf scenarios, pins `ple=q4`, `kv_resident=16384`,
`max_context=204800` recorded in each manifest.

## 2. Quality — 54-prompt suite (truncations: 0 everywhere)

| Arm | C1 | 2a | 2b | 3a | 3b | single-locked | single-unlocked |
|---|---|---|---|---|---|---|---|
| daslab | 54/54 | 54/54 | 54/54 | 54/54 | 54/54 | 54/54 | 54/54 |
| unsloth | 54/54 | 54/54 | 54/54 | 54/54 | 54/54 | 54/54 | 54/54 |
| daslab-q4 | 54/54 | 54/54 | 54/54 | 54/54 | 54/54 | 54/54 | 54/54 |
| unsloth-q4ks | 54/54 | 54/54 | 54/54 | 54/54 | 54/54 | 54/54 | 54/54 |
| strata-balanced | 54/54 | 54/54 | 54/54 | 54/54 | 54/54 | 54/54 | 54/54 |
| strata-compact | 54/54 | **53/54** | **53/54** | 54/54 | 54/54 | 54/54 | 54/54 |

The only miss in the entire matrix is `strata-compact` hard-tool-02 in 2a/2b — a
**cache-size borderline, placement-sensitive, not a tier defect**: that prompt's
expert-cache size flips pass/miss non-monotonically with placement (recorded history:
4864 experts → pass, 6656 → miss, 4096 → miss, 5120 → pass). In 3a/3b and both
single-22G runs the suite is a clean **6×54/54**.

**Finding:** even with the 16 harder discriminators, the suite stays near-saturated
across this quantization band. Quality cannot rank the arms here; **speed and
placement are the discriminators** — consistent with the 12-17 memo's prediction.

## 3. Perf — single-stream decode (primary; bench_harness scenario `single`, n=6, temp 0)

tok/s means:

| Arm | C1 | 2a | 2b | 3a | 3b | single-locked | single-unlocked |
|---|---|---|---|---|---|---|---|
| daslab | 102.9 | 113.8 | **115.9** | 94.8 | 94.3 | 107.1 | 106.6 |
| unsloth | 150.4 | 148.8 | 153.9 | 155.3 | **156.2** | 146.8 | 148.0 |
| daslab-q4 | 109.3 | 110.0 | **112.3** | 110.1 | 111.1 | 109.3 | 109.0 |
| unsloth-q4ks | 108.9 | 108.7 | **110.4** | 108.5 | 109.6 | 92.9 | 92.8 |
| strata-balanced | 108.2 | 121.1 | **125.7** | 121.5 | 124.0 | 108.6 | 107.9 |
| strata-compact | 126.2 | 122.9 | 127.0 | 131.0 | **134.5** | 128.9 | 128.6 |

Key deltas (% single-stream):

| Comparison | daslab | unsloth | daslab-q4 | unsloth-q4ks | balanced | compact |
|---|---|---|---|---|---|---|
| 2a vs C1 (helper 11G→22G) | **+10.6** | −1.1 | +0.6 | −0.2 | **+11.9** | −2.6 |
| 2b vs 2a (22G becomes leader) | +1.8 | +3.4 | +2.1 | +1.6 | +3.8 | +3.3 |
| 3a vs 2b (partner 5060→11G) | **−18.2** | +0.9 | −2.0 | −1.7 | −3.3 | +3.1 |
| 3b vs 3a (unlock, dual) | −0.5 | +0.6 | +0.9 | +1.0 | +2.1 | +2.7 |
| single-unlocked vs single-locked | −0.5 | +0.8 | −0.3 | −0.1 | −0.6 | −0.2 |
| single-unlocked vs 3b (dual→single) | **+13.0** | −5.3 | −1.9 | **−15.3** | −13.0 | −4.4 |

Server/offline (aggregate tok/s, `server`/`offline` scenarios) tell the same story —
appendix A.

## 4. Verdicts

### V1 — Helper VRAM dominates; leader VRAM barely matters
Swapping the *helper* from the 11G to the 22G (C1→2a) moves daslab +10.6% and
strata-balanced +11.9%, while unsloth/unsloth-q4ks are flat (±1%). Promoting the 22G
to *leader* (2a→2b) adds only +1.6–3.8% across the board. **The assisting card's VRAM
is the variable that matters** — expert-cache-bound arms spill into the helper, and a
bigger helper absorbs more of the spill.

### V2 — Helper-card effect isolated (the 2b→3a decomposition)
With the 5060 Ti (16G, Gen3 x4 bridge) replaced by the 11G (Gen3 x4 bridge), **dASLab
IQ3_XXS drops −18.2%** (115.9 → 94.8) while strata-compact *gains* +3.1%. Mechanism
(3a post-run telemetry): daslab's expert cache grows to 6880 experts / 7.28 GiB — the
largest in the matrix, spread across both cards — and the 11G helper becomes the
busiest device (62% util, 177 W vs 39%/110 W on the 22G), with **no throttling**
(65 °C) and 100% engine-side cache hits. The hit is systematic cache-placement
pressure on the narrow-card helper, not a defect. strata-compact (5120 experts /
5.54 GiB) is small enough that the placement works in its favour.

### V3 — turing_unlock is throughput-neutral (capability, not speed)
- Dual (3a→3b): all six arms within **+0.6…+2.7%** (dASLab −0.5%).
- Single-22G A/B (a second identical card, identical pins, locked vs unlocked):
  all six arms within **±1%**, quality 54/54 on both sides.
- Server/offline aggregates agree (3a→3b: dASLab 86→86, unsloth 132→137).

**The unlock (FP16 tensor-core re-enable on these modded cards) does not change
decode throughput on this stack — in either direction.** It is a capability unlock
(FP16 TC paths), not a performance unlock. This is a clean, honest result for the card's owner: the modded card loses
nothing by staying locked, and gains nothing measurable by unlocking, on llama.cpp-class
inference.

### V4 — Equalized dASLab-vs-unsloth (the 12-17 confounders, settled)
All arms share `ple=q4` + `kv_resident=16384`, so this matrix is the equalized-PLE /
equalized-kv comparison the internal controlled-comparison memo asked for (12-17-era confounders: dASLab PLE UD-Q6_K_XL ~21 G vs unsloth UD-Q4_K_XL
~11 G; kv 32768 vs 16384):

| Class | C1 | 2a | 2b | 3a | 3b |
|---|---|---|---|---|---|
| IQ3_XXS: unsloth vs dASLab | +46.2% | +30.8% | +32.8% | +63.8% | **+65.6%** |
| Q4_K_S: dASLab-q4 vs unsloth-q4ks | +0.4% | +1.2% | +1.7% | +1.5% | +1.4% |

At 3.25-bit the unsloth UD build leads by **+31–66%** depending on topology (the gap
widens when the helper is narrow — V2); at 4-bit the two are a **dead tie** (±2%),
consistent with 12-17. (12-17 numbers themselves are engine 0.1.83 / different stack —
cross-reference only, never mixed.)

### V5 — Single-22G viability: mixed; dual still wins where it matters
Removing the helper entirely (single-unlocked vs 3b): dASLab **+13.0%** (helper tax
gone), daslab-q4 −1.9%, compact −4.4% — but unsloth −5.3%, strata-balanced −13.0%,
and **unsloth-q4ks −15.3%** (92.8 vs 109.6). The Q4_K_S arms' ~11.5 GB PLE shard +
trunk no longer fits one 22G card comfortably — the single-card loss is concentrated
exactly where the PLE footprint is largest (hypothesis; VRAM traces for that arm were
not extracted). For the **production model (unsloth UD-IQ3_XXS), dual remains the
right call**: 156.2 vs 148.0 tok/s single-stream, 137 vs 122 server-aggregate.

### V6 — Production topology: keep "(3)" 22G-led dual
Preset "(3)" (id `f36c0e6d`, 22G leader / 11G helper, est. +8%) is validated by 3b:
production model unsloth UD-IQ3_XXS posts its **matrix-best** numbers there (156.2
single / 137 server / 142 offline), strata-compact posts its matrix-best too (134.5),
quality 6×54/54, cache hits 99.7–99.8%, drafts ~74%. The known soft spot — dASLab's
helper-sensitivity (V2) — does not touch the production model. Topology decision
closed.

### V7 — Per-arm matrix bests (single-stream)
dASLab 115.9 (2b) · unsloth **156.2 (3b)** · daslab-q4 112.3 (2b) · unsloth-q4ks
110.4 (2b) · strata-balanced 125.7 (2b) · strata-compact **134.5 (3b)**.

## 5. Methodology & reproducibility

- **Deterministic scoring**: temp 0.0, `reasoning_effort=high`, max_tokens 8192, no
  card sampling; no LLM judge; explicit per-request effort.
- **Pins recorded per run** (manifest): ple=q4, kv_resident=16384, max_context=204800,
  gpu_mode, single-GPU bus/index where applicable; kit sha256 in every manifest.
- **Fresh server per arm**; preflight refuses occupied ports, any GPU process >~500 MiB,
  and an active preset slot; config / `serve --plan` / engine log / nvidia-smi
  before-after captured per arm.
- **Slot-tied roles** (see §1) — leader identity follows physical slot, identical kit
  across all configs; single-GPU selection by **PCI bus** (`--single-gpu-bus`), not
  index, with list-form pins.
- **Unlock attribution** via cmdline arg + dmesg `turing_unlock: unlocked` lines (never
  `lsmod` alone — the module can load inert); both 3b and single-unlocked verified
  unlocked ×2 with MOK cert loaded, module loaded at t≈1.5 s.
- Per-run artifacts: `manifest.json`, `plan.json`, `pinned-config.json`,
  `presets-effective.json`, per-arm `engine.log.jsonl`, `nvidia-smi-before/after.txt`,
  `perf-{single,server,offline}.json` + console tails, `results.json`, `summary.json`.
  Raw run dirs live on the test host (`~/llm-bench/out/`) and are not redistributed; JSON summaries are available on request.

## 6. Limitations

- **2 cards max** (mobo) — dual-22G expert-split, TP2 and third-card stacks are future
  work, not matrix items.
- n=6 per scenario, single host, single engine version (0.1.94 pin); no cross-engine
  or cross-hardware extrapolation.
- Quality suite near-saturated (V-suite note §2) — quality ranks nothing in this band;
  perf/placement discriminate.
- The bridge-chain slot is fixed Gen3 x4; a bridge as a matrix dimension was closed
  (no bridge physically fits the 2080 Ti cards).
- 5060 Ti display-connector fault is a seller claim post-matrix; compute runs unaffected.
- `unsloth-q4ks` single-card loss (V5) is explained by hypothesis (PLE footprint), not
  yet by extracted VRAM traces.

## 7. Attribution & publication notes

Arms and their builders (cite on any publication):

| Arm label | Served model | Builder / family |
|---|---|---|
| daslab | `qwen4-35b-a3b-gsq-rco-iq3_xxs` | **ISTA-DASLab** (ISTA Deep Algorithms and Systems Lab) GSQ-RCO — `hf:ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` |
| daslab-q4 | `qwen4-35b-a3b-gsq-rco-q4_k_s` | ISTA-DASLab GSQ-RCO Q4_K_S |
| unsloth | `qwen4-35b-a3b-ud-iq3_xxs` | **unsloth** UD (Unsloth Dynamic) IQ3_XXS |
| unsloth-q4ks | `qwen4-35b-a3b-custom-ud-q4-k-s` | unsloth UD Q4_K_S (custom build) |
| strata-balanced | `qwen4-35b-a3b-balanced` | **Strata** QAT tier (4.85 bpw) |
| strata-compact | `qwen4-35b-a3b-compact` | Strata QAT floor tier |

Shareable: the battery kit (`run_battery.py`, `quality_suite.py`, gate/window scripts),
this memo set, and the methodology section. **Not** redistributed: model weights (each
builder's own artefacts), raw run dirs (available on request as JSON summaries).

## Appendix A — server/offline aggregate tok/s

| Arm | C1 srv/off | 2a | 2b | 3a | 3b | single-locked | single-unlocked |
|---|---|---|---|---|---|---|---|
| daslab | 92/97 | 105/109 | 108/111 | 86/89 | 86/90 | 101/102 | 98/101 |
| unsloth | 132/139 | 130/136 | 133/140 | 132/143 | **137/142** | 128/134 | 122/135 |
| daslab-q4 | 101/104 | 102/105 | 105/107 | 102/106 | 104/107 | 99/102 | 102/104 |
| unsloth-q4ks | 99/104 | 102/104 | 101/104 | 100/104 | 100/104 | 88/90 | 88/90 |
| strata-balanced | 97/97 | 106/111 | 110/116 | 105/112 | 107/113 | 93/96 | 93/98 |
| strata-compact | 112/117 | 108/114 | 108/116 | 118/123 | **120/125** | 114/120 | 114/120 |

Server scenario held the 100 ms TPOT bound (bound-compliant) in every run; `srv` =
aggregate tok/s under the RPS-target server scenario, `off` = offline batch aggregate.