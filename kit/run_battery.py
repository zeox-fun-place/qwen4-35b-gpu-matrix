#!/usr/bin/env python3
"""Controlled A/B battery for Qwen4-35B-A3B quant variants on a heterogeneous-GPU test workstation.

For each arm: build a pinned Strata run config (identical serving knobs for
all arms), validate it with `strata serve --plan`, start the server in the
foreground as a managed subprocess, wait for readiness, run the deterministic
quality suite (and optionally the perf harness), capture everything, and stop
the server. Each arm gets a fresh server, so run order and cache state are
symmetric.

Arms are resolved at runtime against the locally installed Strata run configs
(`strata models list --installed --json`), so any installed Qwen4 build can be
used: named arms below, or any substring pattern matched against installed
model ids (normalized: case/underscore/hyphen insensitive). Named arms:

    daslab        DASLab GSQ-RCO IQ3_XXS   (3.25-bit, the production baseline)
    unsloth       unsloth UD-IQ3_XXS       (3.25-bit)
    daslab-q4     DASLab GSQ-RCO Q4_K_S    (4.50-bit, catalog build)
    unsloth-q4ks  unsloth UD-Q4_K_S        (4-bit, custom-label install)
    strata-balanced  Strata QAT tier (~4.85 bits/expert, 24 GB band)
    strata-compact   Strata QAT floor tier (v3 repack, 15.26 GB, unmeasured)
    both / all    convenience expansions

Requires: strata CLI on PATH (or ~/.local/bin/strata), the install run configs,
and the model files under /mnt/data/strata/models. Stdlib only. Run from the
kit directory; see README.md.
"""
import argparse
import datetime
import hashlib
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time

KIT_DIR = os.path.dirname(os.path.abspath(__file__))
INSTALL_DIR = os.environ.get(
    "STRATA_INSTALL_DIR", os.path.expanduser("~/.local/share/strata/install")
)
MODELS_DIR = "/mnt/data/strata/models/models/qwen4-35b-a3b"

#: Arm specs. "model_id" is the expected served id; "match" is a normalized
#: substring pattern used to discover the install (works for catalog installs
#: AND custom-label installs, whose ids differ). "config" is the fallback run
#: config name when CLI discovery is unavailable.
ARMS = {
    "daslab": {"model_id": "qwen4-35b-a3b-gsq-rco-iq3_xxs",
               "config": "strata-qwen4-35b-a3b-gsq-rco-iq3_xxs.json",
               "label": "DASLab GSQ-RCO IQ3_XXS"},
    "unsloth": {"model_id": "qwen4-35b-a3b-ud-iq3_xxs",
                "config": "strata-qwen4-35b-a3b-ud-iq3_xxs.json",
                "label": "unsloth UD-IQ3_XXS"},
    "daslab-q4": {"model_id": "qwen4-35b-a3b-gsq-rco-q4_k_s",
                  "config": "strata-qwen4-35b-a3b-gsq-rco-q4_k_s.json",
                  "label": "DASLab GSQ-RCO Q4_K_S",
                  "match": "gsqrcouq4ks"},
    "unsloth-q4ks": {"model_id": None, "config": None,
                     "label": "unsloth UD-Q4_K_S",
                     "match": "udq4ks"},
    "strata-balanced": {"model_id": "qwen4-35b-a3b-balanced",
                        "config": "strata-qwen4-35b-a3b-balanced.json",
                        "label": "Strata Balanced (QAT, ~4.85 bits/expert)",
                        "match": "balanced"},
    "strata-compact": {"model_id": "qwen4-35b-a3b-compact",
                       "config": "strata-qwen4-35b-a3b-compact.json",
                       "label": "Strata Compact v3 (QAT floor, 15.26 GB, unmeasured)",
                       "match": "compact"},
}
PLE = {
    "q4": os.path.join(MODELS_DIR, "Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf"),
    "q6": os.path.join(MODELS_DIR, "Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf"),
}
# --max-context is pinned uniformly on every arm (see the --max-context flag),
# so it is not a per-arm knob here.
SHARED_KNOBS = ["--prefill", "--kv", "--spec",
                 "--vram-reserve-mib", "--expert-cache", "--drafting", "--qwen4_mtp_spec"]
PORTS_TO_CHECK = [47832, 8080, 18500, 40205]  # Desktop/server ports that must be free


def strata_bin():
    b = shutil.which("strata")
    if b:
        return b
    fallback = os.path.expanduser("~/.local/bin/strata")
    if os.path.exists(fallback):
        return fallback
    sys.exit("strata CLI not found on PATH or ~/.local/bin")


def sh(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


def port_free(port):
    with socket.socket() as s:
        s.settimeout(2)
        return s.connect_ex(("127.0.0.1", port)) != 0


def gpu_occupants(min_mib=500):
    r = sh(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
            "--format=csv,noheader,nounits"])
    out = []
    for line in (r.stdout or "").strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 3 and parts[2].isdigit() and int(parts[2]) > min_mib:
            out.append(line)
    return out


def machine_state():
    """Unlock-relevant machine state for A/B validity: records whether the
    turing-unlock kernel argument is present, whether the module is loaded,
    and any boot-log unlock lines, so a locked-vs-unlocked battery can be
    attributed to machine state and not just config."""
    def rd(path):
        try:
            with open(path, errors="replace") as f:
                return f.read().strip()
        except OSError as e:
            return f"<unreadable: {e}>"
    cmdline = rd("/proc/cmdline")
    lsmod = sh(["lsmod"]).stdout or ""
    dmesg = sh(["dmesg"]).stdout or ""
    return {
        "kernel": rd("/proc/sys/kernel/osrelease"),
        "turing_unlock_cmdline_args": [t for t in cmdline.split() if t.startswith("turing_unlock")],
        "turing_unlock_loaded": "turing_unlock" in lsmod,
        "dmesg_turing_unlock_lines": [l for l in dmesg.splitlines() if "turing_unlock" in l][-10:],
    }


def set_flag(args_list, name, value):
    out = []
    found = False
    i = 0
    while i < len(args_list):
        a = args_list[i]
        if a == name:
            found = True
            out.append(name)
            out.append(str(value))
            i += 2
            continue
        out.append(a)
        i += 1
    if not found:
        out.extend([name, str(value)])
    return out


def flag_value(args_list, name):
    for i, a in enumerate(args_list):
        if a == name and i + 1 < len(args_list):
            return args_list[i + 1]
    return None


#: Strata Desktop (AppImage) mounts its bundled control at /tmp/.mount_<random>/usr/lib/Strata/control and writes that
#: absolute path into the run config's cwd; the mount name changes every start and dies when Desktop closes, so a pinned
#: config inheriting it makes `serve` fail with FileNotFoundError before the engine starts (2026-12-17 battery run).
MOUNT_PREFIX = "/tmp/.mount_"


def sanitize_cwd(cfg, cwd_dir):
    """Point cfg's cwd (and any args living inside a dead AppImage mount) at a stable directory we control."""
    cwd = cfg.get("cwd", "")
    if cwd.startswith(MOUNT_PREFIX) or not os.path.isdir(cwd):
        print(f"  cwd {cwd!r} is a dead AppImage mount path (or missing); using {cwd_dir}")
        cfg["cwd"] = cwd_dir
    for i, a in enumerate(cfg.get("args", [])):
        if isinstance(a, str) and a.startswith(MOUNT_PREFIX):
            cand = os.path.join(cwd_dir, os.path.basename(a))
            if os.path.exists(cand):
                cfg["args"][i] = cand
                print(f"  arg {a!r} repointed to {cand}")
            else:
                print(f"  WARNING: arg {a!r} sits inside a dead AppImage mount with no stable equivalent - check it")


def norm_id(s):
    """Normalized model-id form for pattern matching (case/underscore/hyphen insensitive)."""
    return s.lower().replace("_", "").replace("-", "")


def installed_models(sb):
    """{model_id: source_config} of every local Strata run config, via the CLI."""
    r = sh([sb, "models", "list", "--installed", "--json"])
    try:
        data = json.loads(r.stdout)
        return {m["id"]: m.get("source_config", "") for m in data.get("models", [])}
    except Exception:
        return {}


def resolve_arm(name, sb, installed):
    """Resolve an arm name (or ad-hoc substring pattern) to a spec dict
    {model_id, config, label}; {"error": ...} when ambiguous; None when
    nothing installed matches."""
    spec = ARMS.get(name)
    if spec is None:
        pat = norm_id(name)
        matches = [mid for mid in installed if pat in norm_id(mid)]
        if len(matches) == 1:
            return {"model_id": matches[0], "config": installed[matches[0]],
                    "label": matches[0]}
        if not matches:
            return None
        return {"error": f"pattern {name!r} matches {len(matches)} installed models: "
                         + ", ".join(sorted(matches))}
    pat = spec.get("match")
    if pat:
        matches = [mid for mid in installed if norm_id(pat) in norm_id(mid)]
        if len(matches) == 1:
            return {"model_id": matches[0], "config": installed[matches[0]],
                    "label": spec["label"]}
        if len(matches) > 1:
            return {"error": f"arm {name!r} matches {len(matches)} installed models: "
                             + ", ".join(sorted(matches))}
    mid = spec["model_id"]
    if mid and mid in installed:
        return {"model_id": mid, "config": installed[mid], "label": spec["label"]}
    cfg_name = spec.get("config")
    if cfg_name:
        cfg = os.path.join(INSTALL_DIR, cfg_name)
        if os.path.exists(cfg):
            return {"model_id": mid or "", "config": cfg, "label": spec["label"]}
    return None


def resolve_gpu_by_bus(bus):
    """Map a PCI bus address (e.g. 0000:2d:00.0) to a CUDA index via nvidia-smi.

    Case-insensitive; the 8-digit domain (00000000:) normalizes to 0000:.
    Exits with a clear message when nothing matches - fail fast, before any work.
    Added 2026-12-28 for --gpu-mode single (target-card selection; the gate's
    --select-by-bus pattern, same normalization idea).
    """
    def norm(s):
        s = s.strip().lower()
        return "0000:" + s.split(":", 1)[1] if s.startswith("00000000:") else s

    out = sh(["nvidia-smi", "--query-gpu=index,name,memory.total,pci.bus_id",
              "--format=csv,noheader"]).stdout
    for ln in out.strip().splitlines():
        idx, name, mem, bdf = [p.strip() for p in ln.split(",", 3)]
        if norm(bdf) == norm(bus):
            print(f"single mode: {bus} -> CUDA {idx} ({name}, {mem})")
            return int(idx)
    sys.exit(f"--single-gpu-bus {bus}: no matching GPU - nvidia-smi sees: "
             + " | ".join(x.strip() for x in out.strip().splitlines()))


def build_pinned(spec, pins, cwd_dir):
    cfg = json.load(open(spec["config"]))
    args = cfg["args"]
    ple_path = PLE[pins["ple"]]
    if not os.path.exists(ple_path):
        sys.exit(f"PLE file missing: {ple_path}")
    args = set_flag(args, "--ple-gguf", ple_path)
    args = set_flag(args, "--kv-resident", str(pins["kv_resident"]))
    args = set_flag(args, "--max-context", str(pins["max_context"]))
    if pins["gpu_mode"] == "dual":
        cfg["gpu"] = [0, 1]
        cfg["gpu_roles"] = {"0": "helper", "1": "main"}
        cfg["gpu_order"] = "as_given"
        cfg["gpus_asked"] = True
    else:
        # single mode: one GPU only. --single-gpu-bus (added 2026-12-28) is
        # resolved to a CUDA index in main() and stored in pins; without it,
        # legacy CUDA 0. List form matches every verified strata config (the
        # old scalar form was never exercised against a real launch).
        idx = pins.get("single_gpu_index")
        cfg["gpu"] = [idx] if idx is not None else [0]
        cfg.pop("gpu_roles", None)
    cfg["args"] = args
    sanitize_cwd(cfg, cwd_dir)
    return cfg


def check_shared_knobs(specs, pins):
    warns = []
    values = {}
    for name, spec in specs.items():
        cfg_path = spec.get("config") or ""
        if not cfg_path or not os.path.exists(cfg_path):
            continue
        cfg = json.load(open(cfg_path))
        for knob in SHARED_KNOBS:
            v = flag_value(cfg["args"], knob)
            values.setdefault(knob, {})[name] = v
    for knob, per_arm in values.items():
        vals = set(per_arm.values())
        if len(vals) > 1:
            warns.append(f"{knob} differs between install configs: {per_arm} (pinned run will still use each arm's own value)")
    return warns


def preflight(args, specs, pins):
    issues = []
    sb = strata_bin()
    ver = sh([sb, "--version"]).stdout.strip()
    # Per-arm tuning-preset check: presets are slot-bound (hashed from the config's
    # choices, incl. model + context), so a preset that merely EXISTS is not a conflict -
    # only one ACTIVE for an arm's own pinned-config slot would layer onto it. Build each
    # arm's pinned config in a temp dir and ask `presets status`. (Replaces the old blunt
    # presence check, which false-positived on the production 256K preset once the battery
    # pins context uniformly - 2026-12-24.)
    preset_findings = {}
    tmp = tempfile.mkdtemp(prefix="battery-preflight-")
    try:
        for name, spec in specs.items():
            if spec.get("error") or not spec.get("config") or not os.path.exists(spec["config"]):
                continue
            try:
                cfg = build_pinned(spec, pins, tmp)
                cfg_path = os.path.join(tmp, f"{name}-pinned.json")
                with open(cfg_path, "w") as f:
                    json.dump(cfg, f, indent=2)
                st = sh([sb, "presets", "status", cfg_path, "--output", "json"])
                act = (json.loads(st.stdout).get("active") or {})
                if act.get("active"):
                    preset_findings[name] = act.get("name")
                    issues.append(
                        f"arm {name}: tuning preset '{act.get('name')}' is active for this "
                        f"config's slot and would layer onto the pinned config - switch it "
                        f"off for the battery (strata presets off / apply) or --force to accept")
                else:
                    preset_findings[name] = None
            except (Exception, SystemExit) as e:
                issues.append(f"arm {name}: preset check failed: {e}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    for p in PORTS_TO_CHECK + [args.kit_port]:
        if not port_free(p):
            issues.append(f"port {p} is occupied - close Strata Desktop / any running server first")
    occ = gpu_occupants()
    if occ:
        issues.append("GPU compute processes (>500 MiB) running: " + "; ".join(occ))
    for name, spec in specs.items():
        if spec.get("error"):
            issues.append(f"arm {name}: {spec['error']}")
        elif not spec.get("config") or not os.path.exists(spec["config"]):
            issues.append(f"missing install config for {name} ({spec.get('label', name)}) - install the model first")
    if issues and not args.force:
        print("PREFLIGHT FAILED (pass --force to override):")
        for i in issues:
            print("  -", i)
        sys.exit(2)
    if issues:
        print("PREFLIGHT WARNINGS (--force):")
        for i in issues:
            print("  -", i)
    return {"strata_version": ver, "issues": issues, "preset_findings": preset_findings}


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65528), b""):
            h.update(chunk)
    return h.hexdigest()


def nvidia_snapshot(path):
    r = sh(["nvidia-smi"])
    with open(path, "w") as f:
        f.write(r.stdout or r.stderr)


def wait_ready(port, timeout, proc, log_path):
    t0 = time.time()
    last_note = 0
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            tail = ""
            try:
                tail = open(log_path).read()[-2000:]
            except OSError:
                pass
            sys.exit(f"server exited early (code {proc.poll()}):\n{tail}")
        try:
            import urllib.request
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=3) as resp:
                data = json.loads(resp.read())
            ids = [m.get("id") for m in data.get("data", [])]
            if ids:
                return ids[0]
        except Exception:
            pass
        if time.time() - last_note > 15:
            print(f"  waiting for server… ({int(time.time() - t0)}s)", flush=True)
            last_note = time.time()
        time.sleep(2)
    sys.exit(f"server not ready within {timeout}s")


def stop_server(proc, port):
    if proc.poll() is None:
        proc.terminate()
        for _ in range(60):
            if proc.poll() is not None:
                break
            time.sleep(1)
    if proc.poll() is None:
        proc.kill()
        proc.wait()
    for _ in range(15):
        if port_free(port):
            break
        time.sleep(1)


def run_arm(name, spec, args, out_root, sb, pins, manifest):
    arm_dir = os.path.join(out_root, name)
    os.makedirs(arm_dir, exist_ok=True)
    print(f"\n===== ARM {name}: {spec['label']} =====", flush=True)

    cfg = build_pinned(spec, pins, arm_dir)
    pinned_path = os.path.join(arm_dir, "pinned-config.json")
    with open(pinned_path, "w") as f:
        json.dump(cfg, f, indent=2)

    # validate config without starting anything
    plan = sh([sb, "serve", "--profile", pinned_path, "--port", str(args.kit_port),
               "--offline", "--plan", "--output", "json"])
    with open(os.path.join(arm_dir, "plan.json"), "w") as f:
        f.write(plan.stdout or plan.stderr)
    if plan.returncode != 0:
        sys.exit(f"serve --plan failed for {name}:\n{(plan.stderr or plan.stdout)[:1500]}")

    # evidence: model components + effective launch incl. any tuning layer
    insp = sh([sb, "models", "inspect", spec["model_id"], "--output", "json"])
    with open(os.path.join(arm_dir, "models-inspect.txt"), "w") as f:
        f.write(insp.stdout or insp.stderr)
    eff = sh([sb, "presets", "effective", pinned_path, "--output", "json"])
    with open(os.path.join(arm_dir, "presets-effective.json"), "w") as f:
        f.write(eff.stdout or eff.stderr)

    # start server (foreground subprocess, jsonl event log)
    log_path = os.path.join(arm_dir, "engine.log.jsonl")
    logf = open(log_path, "w")
    proc = subprocess.Popen(
        [sb, "serve", "--profile", pinned_path, "--port", str(args.kit_port),
         "--offline", "--output", "jsonl"],
        stdout=logf, stderr=subprocess.STDOUT)
    try:
        model_id = wait_ready(args.kit_port, args.ready_timeout, proc, log_path)
        print(f"  ready; served model id: {model_id}", flush=True)
        manifest["arms"][name]["served_model_id"] = model_id
        nvidia_snapshot(os.path.join(arm_dir, "nvidia-smi-before.txt"))

        suite_cmd = [sys.executable, os.path.join(KIT_DIR, "quality_suite.py"),
                     "--base-url", f"http://127.0.0.1:{args.kit_port}/v1",
                     "--model", model_id,
                     "--prompts", os.path.join(KIT_DIR, "prompts.json"),
                     "--effort", args.effort,
                     "--max-tokens", str(args.max_tokens),
                     "--out", os.path.join(arm_dir, "results.json"),
                     "--request-timeout", str(args.request_timeout)]
        if args.card_sampling:
            suite_cmd.append("--card-sampling")
        else:
            suite_cmd += ["--temp", str(args.temp)]
        if args.only:
            suite_cmd += ["--only"] + args.only
        if args.limit:
            suite_cmd += ["--limit", str(args.limit)]
        rc = subprocess.run(suite_cmd).returncode
        manifest["arms"][name]["suite_rc"] = rc

        perf_on = args.perf or bool(args.perf_scenarios)
        if perf_on:
            scenarios = [s.strip() for s in (args.perf_scenarios or "single").split(",") if s.strip()]
            perf_results = {}
            for scen in scenarios:
                scen_args = ["--scenario", scen]
                if scen == "single":
                    scen_args += ["-n", str(args.perf_n)]
                elif scen == "server":
                    # 2026-12-17 reference params: Poisson 2 rps, n=20,
                    # TTFT <= 2 s / TPOT <= 100 ms bounds (rate sweep parked).
                    scen_args += ["--rps", "2", "-n", "20",
                                  "--ttft-bound-ms", "2000", "--tpot-bound-ms", "100"]
                elif scen == "offline":
                    # 2026-12-17 reference params: concurrency 8, n=16.
                    scen_args += ["--concurrency", "8", "-n", "16"]
                perf_cmd = [sys.executable, os.path.join(KIT_DIR, "bench_harness.py"),
                            "--base-url", f"http://127.0.0.1:{args.kit_port}/v1",
                            "--model", model_id,
                            "--temperature", "0"] + scen_args + [
                            "--out", os.path.join(arm_dir, f"perf-{scen}.json")]
                pr = sh(perf_cmd)
                with open(os.path.join(arm_dir, f"perf-{scen}-console.txt"), "w") as f:
                    f.write(pr.stdout + "\n" + pr.stderr)
                perf_results[scen] = pr.returncode
            manifest["arms"][name]["perf_rc"] = perf_results

        nvidia_snapshot(os.path.join(arm_dir, "nvidia-smi-after.txt"))
        # tail of Strata's own log (config "log" field)
        log_field = cfg.get("log")
        if log_field and os.path.exists(log_field):
            try:
                with open(log_field, errors="replace") as src, \
                     open(os.path.join(arm_dir, "strata-log-tail.txt"), "w") as dst:
                    dst.write("".join(src.readlines()[-400:]))
            except OSError:
                pass
    finally:
        stop_server(proc, args.kit_port)
        logf.close()
    return model_id


def summarize(out_root, arms_run, manifest):
    table = {}
    for arm in arms_run:
        rp = os.path.join(out_root, arm, "results.json")
        if not os.path.exists(rp):
            continue
        doc = json.load(open(rp))
        table[arm] = doc.get("summary", {})
    summary = {"arms": table, "generated": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    with open(os.path.join(out_root, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("\n===== CROSS-ARM SUMMARY =====")
    cats = sorted({c for arm in table for c in table[arm].get("by_category", {})})
    header = "category".ljust(18) + "".join(a.ljust(24) for a in table)
    print(header)
    for cat in cats:
        row = cat.ljust(18)
        for arm in table:
            c = table[arm].get("by_category", {}).get(cat, {})
            row += f"{c.get('ok', '-')}/{c.get('n', '-')}".ljust(24)
        print(row)
    row = "OVERALL".ljust(18)
    for arm in table:
        o = table[arm].get("overall", {})
        row += f"{o.get('ok', '-')}/{o.get('n', '-')} (trunc {o.get('truncated', '-')})".ljust(24)
    print(row)
    print(f"summary written: {os.path.join(out_root, 'summary.json')}")


def parse_arms(spec_str):
    """--arms: comma-separated named arms (daslab, unsloth, daslab-q4,
    unsloth-q4ks) plus the conveniences 'both' and 'all'; any other token is
    treated as a substring pattern against installed model ids."""
    names = []
    for tok in [t.strip() for t in spec_str.split(",") if t.strip()]:
        if tok == "both":
            names += ["daslab", "unsloth"]
        elif tok == "all":
            names += list(ARMS)
        else:
            names.append(tok)
    seen, out = set(), []
    for n in names:
        if n not in seen:
            seen.add(n)
            out.append(n)
    return out


def main():
    ap = argparse.ArgumentParser(description="Controlled A/B quality battery (heterogeneous GPU test host)")
    ap.add_argument("--arms", default="both",
                    help="comma-separated arms: daslab, unsloth, daslab-q4, unsloth-q4ks, "
                         "both, all — or a substring pattern matched against installed model ids")
    ap.add_argument("--effort", default="high", help="reasoning_effort for the suite")
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--card-sampling", action="store_true", help="Qwen4 card sampling instead of greedy")
    ap.add_argument("--pin-ple", choices=("q4", "q6"), default="q4", help="engram shard precision (same for all arms)")
    ap.add_argument("--kv-resident", type=int, default=16384)
    ap.add_argument("--max-context", type=int, default=204800,
                    help="pin --max-context identically on every arm (default 204800, the "
                         "2026-12-17 baseline context; also keeps arms out of other configs' "
                         "tuning-preset slots, which are hashed incl. context)")
    ap.add_argument("--gpu-mode", choices=("dual", "single"), default="dual")
    ap.add_argument("--single-gpu-bus", default=None,
                    help="--gpu-mode single only: run on the GPU at this PCI bus "
                         "(e.g. 0000:2d:00.0; resolved via nvidia-smi). Default: CUDA 0")
    ap.add_argument("--kit-port", type=int, default=47900)
    ap.add_argument("--out", default=None)
    ap.add_argument("--perf", action="store_true", help="also run bench_harness per arm")
    ap.add_argument("--perf-scenarios", default=None,
                    help="comma-separated bench_harness scenarios: single,server,offline — "
                         "implies --perf (server/offline are the serving-parallelism probes; "
                         "2026-12-17 finding: this Strata config processes ~1 stream at a time "
                         "— aggregate ~= single-stream)")
    ap.add_argument("--perf-n", type=int, default=6)
    ap.add_argument("--ready-timeout", type=int, default=900)
    ap.add_argument("--request-timeout", type=float, default=900.0)
    ap.add_argument("--only", nargs="*", help="suite categories only")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--force", action="store_true", help="override preflight refusals")
    ap.add_argument("--plan-only", action="store_true", help="build pinned configs + validate plans, no GPU")
    args = ap.parse_args()

    sb = strata_bin()
    arms_run = parse_arms(args.arms)
    installed = installed_models(sb)
    specs = {}
    for name in arms_run:
        r = resolve_arm(name, sb, installed)
        if r is None:
            r = {"error": f"no installed model matches {name!r} - install it first "
                          f"(see README: strata install / strata launch --model-path)"}
        specs[name] = r
    pins = {"ple": args.pin_ple, "kv_resident": args.kv_resident, "gpu_mode": args.gpu_mode,
            "max_context": args.max_context}
    if args.gpu_mode == "single":
        if args.single_gpu_bus:
            pins["single_gpu_bus"] = args.single_gpu_bus
            pins["single_gpu_index"] = resolve_gpu_by_bus(args.single_gpu_bus)
    elif args.single_gpu_bus:
        print(f"  note: --single-gpu-bus ignored in --gpu-mode {args.gpu_mode}",
              file=sys.stderr)

    ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%d-%H%M%S")
    out_root = args.out or os.path.join(KIT_DIR, "out", ts)
    os.makedirs(out_root, exist_ok=True)

    manifest = {
        "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "arms": {a: {} for a in arms_run},
        "pins": pins,
        "suite_params": {"effort": args.effort, "max_tokens": args.max_tokens,
                         "temp": args.temp, "card_sampling": args.card_sampling},
        "kit_files": {},
    }
    for fname in ("quality_suite.py", "run_battery.py", "prompts.json", "bench_harness.py", "README.md"):
        p = os.path.join(KIT_DIR, fname)
        if os.path.exists(p):
            manifest["kit_files"][fname] = sha256_of(p)
    manifest["machine_state"] = machine_state()

    if args.plan_only:
        print("== plan-only: building pinned configs and validating ==")
        for name in arms_run:
            spec = specs[name]
            if spec.get("error") or not spec.get("config"):
                print(f"  {name}: SKIPPED - {spec.get('error') or 'install config missing'}")
                continue
            arm_dir = os.path.join(out_root, name)
            os.makedirs(arm_dir, exist_ok=True)
            cfg = build_pinned(spec, pins, arm_dir)
            pinned_path = os.path.join(arm_dir, "pinned-config.json")
            with open(pinned_path, "w") as f:
                json.dump(cfg, f, indent=2)
            plan = sh([sb, "serve", "--profile", pinned_path, "--port", str(args.kit_port),
                       "--offline", "--plan", "--output", "json"])
            with open(os.path.join(arm_dir, "plan.json"), "w") as f:
                f.write(plan.stdout or plan.stderr)
            status = "OK" if plan.returncode == 0 else "FAILED"
            print(f"  {name} ({spec['label']}): plan {status}")
            if plan.returncode != 0:
                print((plan.stderr or plan.stdout)[:1000])
        with open(os.path.join(out_root, "manifest.json"), "w") as f:
            json.dump(manifest, f, indent=2)
        return

    pf = preflight(args, specs, pins)
    manifest["preflight"] = pf
    for w in check_shared_knobs(specs, pins):
        print("  note:", w)

    for name in arms_run:
        spec = specs[name]
        if spec.get("error") or not spec.get("config") or not os.path.exists(spec["config"]):
            print(f"  {name}: skipped ({spec.get('error') or 'install config missing'})")
            continue
        run_arm(name, spec, args, out_root, sb, pins, manifest)

    manifest["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    with open(os.path.join(out_root, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    summarize(out_root, arms_run, manifest)
    print(f"\nall captures in: {out_root}")


if __name__ == "__main__":
    main()