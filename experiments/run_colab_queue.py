"""Resumable, disconnect-proof runner for all IEEE Access Revision R1 experiments on Google Colab (or any GPU).

Every finished job writes its `results.json` (plus 0.4 MB trainable `.pt` checkpoints) directly into
`RUNS_DIR` (e.g., `/content/drive/MyDrive/gend_revision_runs`). If a Colab session disconnects, simply
re-run the exact same command — every completed job is automatically skipped.

Example Colab setup:
  export GEND_DATASETS=/content/datasets
  export RUNS_DIR=/content/drive/MyDrive/gend_revision_runs
  export RADIAL_GPU_FRACTION=0.95
  python experiments/run_colab_queue.py --phase all

Select individual phases with:
  --phase screen | p1 | p2_dev | p2_test | p3 | p4 | p5 | all
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

EXPERIMENTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXPERIMENTS_DIR.parent
PYTHON = sys.executable

INIT_DEFAULT = str(REPO_ROOT / "demo" / "weights" / "gend_base_trainable.pt")
J4_TARGET_DEV_GAIN = 1.0273  # Registered J4 dev-matched plasticity target (percentage points)
EWC_MODES = ("actual_batch", "per_sample")
EWC_WEIGHTS = ("10", "100", "1000", "10000", "100000")
GPL_RATES = ("2e-4", "3e-4", "5e-4", "7e-4")

LONG9_STREAM = "FF,DFDCP#1,DFD#1,DFDCP#2,DFD#2,DFDCP#3,DFD#3,DFDCP#4,DFD#4,CDF"


def runs_dir() -> Path:
    return Path(os.environ.get("RUNS_DIR", str(EXPERIMENTS_DIR / "runs")))


def is_done(tag: str, run_name: str, stream: str, need_panel: bool = False) -> bool:
    p = runs_dir() / tag / run_name / "results.json"
    if not p.is_file():
        return False
    try:
        with p.open() as handle:
            d = json.load(handle)
        if need_panel and (not d.get("panel") or not p.with_name("panel_preds.json").is_file()):
            return False
        return [stage["after"] for stage in d["stages"]] == stream.split(",")
    except (OSError, ValueError, KeyError, TypeError):
        return False


def run_cmd(cmd: list[str], label: str, dry_run: bool = False):
    print(f"\n>>> [{time.strftime('%H:%M:%S')}] {label}", flush=True)
    print("    " + " ".join(cmd), flush=True)
    if dry_run:
        return
    env = os.environ.copy()
    env["PYTHONPATH"] = str(EXPERIMENTS_DIR) + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env.setdefault("RADIAL_GPU_FRACTION", "0.95")
    t0 = time.time()
    rc = subprocess.call(cmd, env=env, cwd=str(REPO_ROOT))
    dt = (time.time() - t0) / 60.0
    print(f"<<< [{time.strftime('%H:%M:%S')}] {label} finished rc={rc} in {dt:.1f} min", flush=True)
    if rc != 0:
        raise RuntimeError(f"Job failed (rc={rc}): {label}")


def stream_job(
    tag: str,
    run_name: str,
    method: str,
    seed: int,
    init: str,
    eval_role: str = "test",
    panel: bool = True,
    stream: str = "FF,DFDCP,DFD,CDF",
    extra: list[str] | None = None,
    dry_run: bool = False,
):
    if is_done(tag, run_name, stream, need_panel=panel):
        print(f"[SKIP] {tag}/{run_name} (already complete)", flush=True)
        return
    cmd = [
        PYTHON,
        str(EXPERIMENTS_DIR / "stream.py"),
        "--method", method,
        "--seed", str(seed),
        "--init", init,
        "--eval-role", eval_role,
        "--stream", stream,
        "--tag", tag,
        "--run-name", run_name,
    ]
    if panel:
        cmd.append("--panel")
    if extra:
        cmd.extend(extra)
    run_cmd(cmd, f"{tag}/{run_name}", dry_run=dry_run)


def dev_gain_from_results(path: Path) -> float:
    import numpy as np
    d = json.load(open(path))
    stream = d["args"]["stream"].split(",")
    stages = d["stages"]
    gains = []
    for j in range(1, len(stages)):
        t = stream[j].split("#")[0]
        g = (stages[j]["dev"][t]["auroc"] - stages[j - 1]["dev"][t]["auroc"]) * 100.0
        gains.append(g)
    return float(np.mean(gains))


def ewc_penalty_ratio(results: dict) -> float:
    ratios = [
        epoch["ewc_weighted"] / max(abs(epoch["gend"]), 1e-8)
        for stage in results["stages"][1:]
        for epoch in stage["train_log"]
        if "ewc_weighted" in epoch and "gend" in epoch
    ]
    return sum(ratios) / len(ratios) if ratios else 0.0


def completed_dev_result(tag: str, name: str) -> Path:
    if not is_done(tag, name, "FF,DFDCP,DFD,CDF"):
        raise RuntimeError(f"Complete {tag}/{name} before starting the sealed test.")
    path = runs_dir() / tag / name / "results.json"
    args = json.loads(path.read_text())["args"]
    if args["eval_role"] != "dev" or args["seed"] != 0:
        raise RuntimeError(f"Expected development data and seed 0 at {path}.")
    return path


# ----------------------------------------------------------------------------- Phase runners

def phase_screen(args) -> str:
    out = runs_dir() / "r1_p1_screen" / "df40_screening.json"
    if out.is_file() and not args.dry_run:
        d = json.load(open(out))
        print(f"[SKIP] DF40 screening already done -> selected={d['selected']}", flush=True)
        return d["selected"][0]
    cmd = [
        PYTHON,
        str(EXPERIMENTS_DIR / "df40_screen.py"),
        "--init", args.init,
        "--role", "dev",
        "--out", str(out),
    ]
    run_cmd(cmd, "R1-P1 DF40 eligibility screening (dev)", dry_run=args.dry_run)
    if args.dry_run:
        return args.hard_task or "DF40_wav2lip"
    d = json.load(open(out))
    return d["selected"][0]


def phase_p1(args, hard_task: str):
    """R1 Point 1: Hard modern-generator update task (standalone FF->HARD and appended S1->HARD, 5 seeds)."""
    methods = [
        ("seq", "seq", []),
        ("lwf_l2", "lwf", ["--lam", "2.0"]),
        ("ga_l3", "realkd", ["--lam", "3.0"]),
        ("ga_lwf", "realkd_lwf", ["--lam", "1.0"]),
    ]
    # 1) Standalone FF -> HARD (isolates hard-task learning without prior stream drift)
    for seed in args.seeds:
        for mname, method, extra in methods:
            stream_job(
                tag=f"r1_p1_standalone_{hard_task}",
                run_name=f"{mname}_seed{seed}",
                method=method,
                seed=seed,
                init=args.init,
                eval_role="test",
                panel=True,
                stream=f"FF,{hard_task}",
                extra=extra,
                dry_run=args.dry_run,
            )
    # 2) Appended stream FF -> DFDCP -> DFD -> CDF -> HARD
    for seed in args.seeds:
        for mname, method, extra in methods:
            stream_job(
                tag=f"r1_p1_stream_{hard_task}",
                run_name=f"{mname}_seed{seed}",
                method=method,
                seed=seed,
                init=args.init,
                eval_role="test",
                panel=True,
                stream=f"FF,DFDCP,DFD,CDF,{hard_task}",
                extra=extra,
                dry_run=args.dry_run,
            )


def phase_p2_dev(args):
    """R1 Point 3 (dev sweeps): tune EWC and GPL to J4 dev-matched gain G* = 1.0273."""
    for mode in EWC_MODES:
        for lam in EWC_WEIGHTS:
            stream_job(
                tag="r1_p2_ewc_dev",
                run_name=f"ewc_{mode}_l{lam}",
                method="ewc",
                seed=0,
                init=args.init,
                eval_role="dev",
                panel=False,
                extra=["--ewc-mode", mode, "--lam", lam, "--eval-light"],
                dry_run=args.dry_run,
            )
    for lr in GPL_RATES:
        stream_job(
            tag="r1_p2_gpl_dev",
            run_name=f"gpl_lr{lr}",
            method="gpl",
            seed=0,
            init=args.init,
            eval_role="dev",
            panel=False,
            extra=["--lr", lr, "--eval-light"],
            dry_run=args.dry_run,
        )


def phase_p2_test(args):
    """R1 Point 3 (5-seed sealed test): auto-select dev config closest to G*=1.0273 and run seeds 0..4."""
    # Dry runs only print example commands. Real runs require the complete dev grid.
    best_ewc = ("per_sample", "1000")
    best_lr = "3e-4"
    if not args.dry_run:
        active = []
        for mode in EWC_MODES:
            for lam in EWC_WEIGHTS:
                name = f"ewc_{mode}_l{lam}"
                result = completed_dev_result("r1_p2_ewc_dev", name)
                gain = dev_gain_from_results(result)
                ratio = ewc_penalty_ratio(json.loads(result.read_text()))
                print(f"[P2-EWC-DEV] {name:28s} dev_gain={gain:+.4f}  ewc_ratio={ratio:.5f}", flush=True)
                if ratio >= 0.01:
                    active.append((abs(gain - J4_TARGET_DEV_GAIN), gain, ratio, mode, str(float(lam))))
        if not active:
            raise RuntimeError("No EWC dev candidate meets the 0.01 penalty-ratio threshold.")
        _, gain, ratio, mode, lam = min(active)
        best_ewc = (mode, lam)
        print(f"[P2] Selected EWC {mode}, lambda={lam}: dev gain={gain:.4f}, ewc_ratio={ratio:.5f}", flush=True)

        candidates = []
        for lr in GPL_RATES:
            result = completed_dev_result("r1_p2_gpl_dev", f"gpl_lr{lr}")
            gain = dev_gain_from_results(result)
            candidates.append((abs(gain - J4_TARGET_DEV_GAIN), gain, str(float(lr))))
        _, gain, best_lr = min(candidates)
        print(f"[P2] Selected GPL lr={best_lr}: dev gain={gain:.4f}", flush=True)

    for seed in args.seeds:
        stream_job(
            tag="r1_p2_ewc_test",
            run_name=f"ewc_{best_ewc[0]}_l{best_ewc[1]}_seed{seed}",
            method="ewc",
            seed=seed,
            init=args.init,
            eval_role="test",
            panel=True,
            extra=["--ewc-mode", best_ewc[0], "--lam", best_ewc[1]],
            dry_run=args.dry_run,
        )

    for seed in args.seeds:
        stream_job(
            tag="r1_p2_gpl_test",
            run_name=f"gpl_lr{best_lr}_seed{seed}",
            method="gpl",
            seed=seed,
            init=args.init,
            eval_role="test",
            panel=True,
            extra=["--lr", best_lr],
            dry_run=args.dry_run,
        )


def phase_p3(args):
    """R1 Point 4: WiSE-FT stagewise (5 seeds on S1) + GA (lam=3) multi-setting replication."""
    # 1) Reuse identical S1 stage checkpoints from P1 stream (stages FF->DFDCP->DFD->CDF) if present, else generate
    def seq_dir(seed: int) -> Path:
        p1_dir = runs_dir() / "r1_p1_stream_DF40_sadtalker" / f"seq_seed{seed}"
        if all((p1_dir / f"after_{t}.pt").is_file() for t in ("DFDCP", "DFD", "CDF")):
            return p1_dir
        return runs_dir() / "r1_p3_seq_s1" / f"seq_seed{seed}"

    for seed in args.seeds:
        sd = seq_dir(seed)
        if all((sd / f"after_{t}.pt").is_file() for t in ("DFDCP", "DFD", "CDF")) and not args.dry_run:
            print(f"[REUSE] S1 Seq. FT checkpoints for seed {seed} from {sd.parent.name}/{sd.name}", flush=True)
            continue
        stream_job(
            tag="r1_p3_seq_s1",
            run_name=f"seq_seed{seed}",
            method="seq",
            seed=seed,
            init=args.init,
            eval_role="test",
            panel=True,
            dry_run=args.dry_run,
        )

    # 2) WiSE-FT dev sweep on seed 0 -> pick alpha* closest to G*=1.0273 -> evaluate 5 seeds on test + panel
    dev_out = runs_dir() / "r1_p3_wiseft" / "seq_seed0_dev.json"
    if not dev_out.is_file() or args.dry_run:
        run_cmd(
            [
                PYTHON, str(EXPERIMENTS_DIR / "wise_ft.py"),
                "--init", args.init,
                "--run-dir", str(seq_dir(0)),
                "--eval-role", "dev",
                "--stagewise",
                "--alphas", "0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0",
                "--out", str(dev_out),
            ],
            "R1-P3 WiSE-FT dev alpha sweep (seed 0)",
            dry_run=args.dry_run,
        )

    best_alpha = "0.50"
    if dev_out.is_file() and not args.dry_run:
        wd = json.load(open(dev_out))["alphas"]
        best_alpha = min(wd.keys(), key=lambda a: abs(wd[a]["gain"] - J4_TARGET_DEV_GAIN))
        print(f"[P3] Selected WiSE-FT alpha*={best_alpha} (dev gain={wd[best_alpha]['gain']:.4f})", flush=True)

    for seed in args.seeds:
        alphas_str = "0,0.25,0.5,0.75,1.0" if seed == 0 else best_alpha
        if best_alpha not in alphas_str.split(","):
            alphas_str = f"{best_alpha},{alphas_str}"
        test_out = runs_dir() / "r1_p3_wiseft" / f"seq_seed{seed}_test.json"
        if test_out.is_file() and not args.dry_run:
            print(f"[SKIP] WiSE-FT test seed {seed} already done", flush=True)
            continue
        run_cmd(
            [
                PYTHON, str(EXPERIMENTS_DIR / "wise_ft.py"),
                "--init", args.init,
                "--run-dir", str(seq_dir(seed)),
                "--eval-role", "test",
                "--stagewise",
                "--panel",
                "--alphas", alphas_str,
                "--out", str(test_out),
            ],
            f"R1-P3 WiSE-FT test + panel (seed {seed}, alphas={alphas_str})",
            dry_run=args.dry_run,
        )

    # 3) GA alone (lam=3) multi-setting replications: S2, S3, PE backbone, Long-9
    stream_job("r1_p3_ga3_repl", "ga_l3_S2_seed0", "realkd", 0, args.init, "test", True, "FF,DFDCP,CDF,DFD", ["--lam", "3.0"], args.dry_run)
    stream_job("r1_p3_ga3_repl", "ga_l3_S3_seed0", "realkd", 0, args.init, "test", True, "FF,DFD,DFDCP,CDF", ["--lam", "3.0"], args.dry_run)
    stream_job("r1_p3_ga3_repl", "ga_l3_PE_seed0", "realkd", 0, "yermandy/GenD_PE_L", "test", True, "FF,DFDCP,DFD,CDF", ["--lam", "3.0"], args.dry_run)
    stream_job("r1_p3_ga3_repl", "ga_l3_long9_seed0", "realkd", 0, args.init, "test", True, LONG9_STREAM, ["--lam", "3.0", "--eval-light"], args.dry_run)


def phase_p4(args):
    """R1 Point 5: Multi-seed mechanism controls (randkd, fakekd across seeds 0..4 on S1)."""
    for seed in args.seeds:
        stream_job("r1_p4_controls", f"randkd_seed{seed}", "randkd", seed, args.init, "test", True, extra=["--lam", "1.0"], dry_run=args.dry_run)
        stream_job("r1_p4_controls", f"fakekd_seed{seed}", "fakekd", seed, args.init, "test", True, extra=["--lam", "1.0"], dry_run=args.dry_run)


def phase_p5(args):
    """R1 Point 6: Source-paired few-shot (--paired) and end-to-end largest-face (--crop-mode largest) on S1."""
    methods = [
        ("seq", "seq", []),
        ("lwf_l2", "lwf", ["--lam", "2.0"]),
        ("ga_l3", "realkd", ["--lam", "3.0"]),
        ("ga_lwf", "realkd_lwf", ["--lam", "1.0"]),
    ]
    flags_by_condition = {"paired": ["--paired"], "largest": ["--crop-mode", "largest"]}
    conditions = flags_by_condition if args.p5_condition == "both" else (args.p5_condition,)
    for condition in conditions:
        for seed in args.seeds:
            for mname, method, extra in methods:
                stream_job(
                    tag=f"r1_p5_{condition}",
                    run_name=f"{mname}_{condition}_seed{seed}",
                    method=method,
                    seed=seed,
                    init=args.init,
                    eval_role="test",
                    panel=True,
                    extra=extra + flags_by_condition[condition],
                    dry_run=args.dry_run,
                )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--phase", default="all", choices=["screen", "p1", "p2_dev", "p2_test", "p3", "p4", "p5", "all"])
    ap.add_argument("--init", default=INIT_DEFAULT)
    ap.add_argument("--seeds", default="0,1,2,3,4", help="Comma-separated seeds")
    ap.add_argument("--p5-condition", default="both", choices=("both", "paired", "largest"),
                    help="Run one or both crop/sampling controls in P5")
    ap.add_argument("--hard-task", default=None, help="Override DF40 hard task (otherwise auto-selected from screening)")
    ap.add_argument("--dry-run", action="store_true", help="Print commands without executing")
    args = ap.parse_args()
    args.seeds = [int(s) for s in args.seeds.split(",") if s.strip()]

    print(f"RUNS_DIR={runs_dir()} | GEND_DATASETS={os.environ.get('GEND_DATASETS', '(default)')} | seeds={args.seeds}", flush=True)

    if args.phase == "screen":
        phase_screen(args)
    elif args.phase == "p1":
        ht = args.hard_task or phase_screen(args)
        phase_p1(args, ht)
    elif args.phase == "p2_dev":
        phase_p2_dev(args)
    elif args.phase == "p2_test":
        phase_p2_test(args)
    elif args.phase == "p3":
        phase_p3(args)
    elif args.phase == "p4":
        phase_p4(args)
    elif args.phase == "p5":
        phase_p5(args)
    elif args.phase == "all":
        ht = args.hard_task or phase_screen(args)
        phase_p1(args, ht)
        phase_p3(args)
        phase_p2_dev(args)
        phase_p2_test(args)
        phase_p5(args)
        phase_p4(args)
    print("\nALL REQUESTED COLAB QUEUE PHASES COMPLETE.", flush=True)


if __name__ == "__main__":
    main()
