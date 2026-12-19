"""Screen all four DF40 modern-generator candidates on dev with the clean base GenD checkpoint (R1 Point 1).

Evaluates DF40_pixart, DF40_SiT, DF40_sadtalker, and DF40_wav2lip on their dev splits (unseen FF dev reals
vs. disjoint DF40 fakes), reports AUROC, ACC@0.5, and TPR@5%FPR for every screened candidate regardless of
outcome, and flags all candidates satisfying the pre-registered eligibility rule (base AUROC <= 75.0%).

Usage:
  PYTHONPATH=experiments python experiments/df40_screen.py \
      --init demo/weights/gend_base_trainable.pt --out results/df40_screening.json
"""

import argparse
import json
import os
import sys
import time

import numpy as np
from sklearn.metrics import roc_curve

EXPERIMENTS_DIR = os.path.dirname(os.path.abspath(__file__))
if EXPERIMENTS_DIR not in sys.path:
    sys.path.insert(0, EXPERIMENTS_DIR)

from common import DEVICE, load_model, load_registration, score, videos  # noqa: E402


def tpr_at_fpr(y, p, target_fpr=0.05):
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.interp(target_fpr, fpr, tpr))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--init", default="demo/weights/gend_base_trainable.pt")
    ap.add_argument("--role", default="dev", choices=["dev", "test"])
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--per-video", type=int, default=8)
    ap.add_argument("--threshold", type=float, default=75.0, help="Pre-registered eligibility ceiling (AUROC %)")
    ap.add_argument("--out", default="results/df40_screening.json")
    args = ap.parse_args()

    reg = load_registration()
    model = load_model(args.init)
    cands = [t for t in ("DF40_pixart", "DF40_SiT", "DF40_sadtalker", "DF40_wav2lip") if t in reg["tasks"]]
    assert cands, "No DF40_* tasks found; ensure experiments/registration/df40_splits_v1.json exists"

    report = {
        "init": args.init,
        "role": args.role,
        "device": str(DEVICE),
        "eligibility_auroc_max_pct": args.threshold,
        "candidates": {},
        "eligible": [],
    }
    print(f"Screening {len(cands)} DF40 candidates on {args.role} ({DEVICE}):", flush=True)
    for task in cands:
        t0 = time.time()
        vlist = videos(reg, task, args.role)
        summary, preds = score(model, vlist, per_video=args.per_video, batch=args.batch, return_preds=True)
        y = np.array(preds["label"])
        p = np.array(preds["p_fake"])
        auroc_pct = summary["auroc"] * 100.0
        t5 = tpr_at_fpr(y, p, 0.05) * 100.0
        t1 = tpr_at_fpr(y, p, 0.01) * 100.0
        eligible = auroc_pct <= args.threshold
        entry = {
            **summary,
            "auroc_pct": round(auroc_pct, 2),
            "acc@0.5_pct": round(summary["acc@0.5"] * 100.0, 2),
            "tpr@5fpr_pct": round(t5, 2),
            "tpr@1fpr_pct": round(t1, 2),
            "eligible": eligible,
            "elapsed_sec": round(time.time() - t0, 1),
        }
        report["candidates"][task] = entry
        if eligible:
            report["eligible"].append(task)
        tag = "ELIGIBLE (<=75%)" if eligible else "above threshold"
        print(
            f"  {task:16s}  AUROC={auroc_pct:6.2f}%  ACC@0.5={entry['acc@0.5_pct']:6.2f}%  "
            f"TPR@5%FPR={t5:6.2f}%  n={summary['n_real']}+{summary['n_fake']}  [{tag}] ({entry['elapsed_sec']}s)",
            flush=True,
        )

    # Sort eligible by lowest base AUROC first; if none <= threshold, still record hardest candidate
    ordered = sorted(cands, key=lambda t: report["candidates"][t]["auroc_pct"])
    report["hardest_candidate"] = ordered[0]
    report["selected"] = sorted(report["eligible"], key=lambda t: report["candidates"][t]["auroc_pct"]) or [ordered[0]]

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(report, open(args.out, "w"), indent=2)
    print(f"Selected hard task(s): {report['selected']} -> wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
