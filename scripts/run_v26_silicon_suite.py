import argparse
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys

LING_BOX = "RTX 3090, 64 GB RAM, KC3000-class NVMe"
SPECS = {
    "S1": ("DeepSeek smoke", "24/32 GB GPU, 64 GB RAM, >=450 GB free NVMe",
           "Coherent on 3 prompts, Engram not resident in RAM, no OOM, receipt saved."),
    "S2": ("Prefill matrix", LING_BOX,
           "Match greedy tokens, decode within noise, prompt 2 prefill >=10% faster or keep OFF."),
    "S3": ("Expert trace", LING_BOX,
           "Wave nvme_bytes (+ conditional residual only if in-graph N>=4 and no rows=4) within 5% of phase_ledger.prefill.demand_direct_bytes."),
    "S4": ("Attention profile", "24 GB+ GPU",
           "Nsight Systems: flash_attn_ext* >=1/11 of total decode GPU kernel time at both loads."),
    "S5": ("CUDA regression", "RTX 3090 and RTX 5090",
           "Match greedy tokens and stay within noise of v2.5.1 defaults on each GPU."),
}


def engine_pin():
    script = Path(__file__).with_name("build_linux_cuda.sh").read_text(encoding="utf-8")
    match = re.search(r'CHONK_ENGINE_COMMIT:-([0-9a-f]{40})\}', script)
    if not match:
        raise SystemExit("Missing CHONK_ENGINE_COMMIT pin")
    return match[1]


def phase_bytes(stats):
    ledger = stats.get("phase_ledger") or {}
    fields = {}
    for phase in ("prefill", "decode"):
        for key in ("demand_direct_bytes", "demand_host_bytes"):
            value = ledger.get(phase, {}).get(key)
            valid = ledger.get("available", True) and type(value) is int and value >= 0
            fields[f"{phase}_{key}"] = value if valid else None
    return fields


def arms(test, launcher, sha):
    def arm(label, model, flags=(), engine_sha=sha, **env):
        return dict(label=label, command=[*launcher, "run", model, *flags], env=env, engine_sha=engine_sha,
                    chonk_stats_endpoint="GET /chonk_stats", per_phase_bytes=phase_bytes({}))

    if test == "S1":
        yield arm("3 prompts", "deepseek41")
    elif test == "S2":
        for ub in ("512", "2048", "4096"):
            for label, value in zip("ABA", "010"):
                yield dict(arm(label, "ling33:IQ2_XS", ["-ub", ub], CHONK_PREFILL_TIER_SPARSE=value),
                           prompt_tokens=[113, 1024, 4096])
    elif test == "S3":
        for limit, label in [("8", "Default max-in-graph=8 (conditional residual)"), ("0", "In-graph disabled (require rows=4 wave)")]:
            yield dict(arm(label, "ling33:IQ2_XS", ["-np", "1", "-ub", "512"], LLAMA_MOE_PREFILL_TRACE="1",
                           LLAMA_MOE_CACHE_STATS="1", LLAMA_MOE_CACHE_MAX_IN_GRAPH=limit,
                           LLAMA_MOE_CACHE_IN_GRAPH="1" if limit == "8" else "0"), server_command=["{server}"])
    elif test == "S4":
        for slots in (8, 16):
            flags = ["-np", str(slots), "-c", str(4096 * slots)]
            yield dict(arm(f"{slots} agents", "qwen4", flags), min_shared_prefix_tokens=2048, kv_type="q8_0",
                       server_command=["nsys", "profile", "--stats=true", "-o", f"qwen4-{slots}", "{server}", "--kv-unified"])
    elif test == "S5":
        for label in "ABA":
            if label == "A":
                yield arm("A v2.5.1", "nemochonk", ["--bin-dir", "build/v2.5.1/bin"], "v2.5.1")
            else:
                yield arm("B candidate", "nemochonk")


def execute(run, stats_dir):
    path = stats_dir / run["stats_file"] if stats_dir else None
    cmd, env = run["command"], os.environ.copy()
    run["returncode"] = None
    try:
        if path and (not stats_dir.is_dir() or path.exists()):
            raise ValueError("Use a fresh stats directory")
        if "server_command" in run:
            plan = json.loads(subprocess.check_output(cmd, env=env))
            env.update(plan["env"])
            cmd = run["server_command"].copy()
            i = cmd.index("{server}")
            cmd[i:i + 1] = plan["cmd"]
            if "kv_type" in run and any(cmd[cmd.index(k) + 1] != run["kv_type"] for k in ("-ctk", "-ctv")):
                raise ValueError("Expected Q8_0 KV")
        env.update(run["env"])
        print(run["stats_file"], file=sys.stderr)
        run["returncode"] = subprocess.run(cmd, env=env, stdout=sys.stderr).returncode
        if path and (path.exists() or run["returncode"] == 0):
            run["per_phase_bytes"].update(phase_bytes(json.loads(path.read_bytes())))
        return run["returncode"] == 0
    except subprocess.CalledProcessError as exc:
        run["returncode"] = exc.returncode
    except (OSError, ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
        print(exc, file=sys.stderr)
    return False


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--test", choices=[*SPECS, "all"], default="all")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--stats-dir", type=Path, help="Fresh directory for live /chonk_stats snapshots")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Print the plan only (default)")
    mode.add_argument("--run", action="store_true", help="Launch only after explicit budget approval")
    parser.add_argument("--seed", type=int, default=42, help="Seed for the prompt client")
    parser.add_argument("--chonk-cmd", default="python chonk_launch.py")
    parser.add_argument("--engine-sha")
    args = parser.parse_args()
    windows = os.name == "nt" or re.match(r'^"?[A-Za-z]:\\', args.chonk_cmd)
    launcher = [s.strip('"') for s in shlex.split(args.chonk_cmd, posix=not windows)]
    if not launcher:
        parser.error("Empty launcher")
    tests, queue = [], []
    receipt = dict(schema_version=1, verification_stage="dry_run", engine_sha=args.engine_sha or engine_pin(),
                   seed=args.seed, tests=tests)
    for test in SPECS if args.test == "all" else [args.test]:
        name, box, criteria = SPECS[test]
        runs = list(arms(test, launcher, receipt["engine_sha"]))
        for i, run in enumerate(runs, 1):
            run["stats_file"] = f"{test}-{i}.json"
            run["env"]["SILICON_SEED"] = str(args.seed)
            if "server_command" in run:
                run["command"].extend(["--no-draft", "--print-cmd", "--json"])
        queue.extend(runs)
        first = runs[0]
        tests.append(dict(id=test, name=name, box=box, pass_criteria=criteria, arms=runs,
                          command=first["command"], env=first["env"], per_phase_bytes=first["per_phase_bytes"]))

    def payload():
        return json.dumps(receipt, indent=2) + "\n"
    if args.run:
        for run in queue:
            ok = execute(run, args.stats_dir)
            stage = "executed" if run is queue[-1] else "running"
            receipt["verification_stage"] = stage if ok else "failed"
            if args.out:
                args.out.write_bytes(payload().encode("ascii"))
            if not ok:
                break
    if not args.out:
        sys.stdout.write(payload())
    elif not args.run:
        args.out.write_bytes(payload().encode("ascii"))
    return int(receipt["verification_stage"] == "failed")


if __name__ == "__main__":
    sys.exit(main())
