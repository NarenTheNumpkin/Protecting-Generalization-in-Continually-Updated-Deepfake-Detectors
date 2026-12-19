"""Audit unseen-panel weighting sensitivity directly from archived JSON summaries (CPU only, no dataset needed).

Computes five-seed S1 means, standard deviations, deltas vs. the fixed base checkpoint, and Holm-adjusted
one-sided paired t-tests (S-H1..S-H5) under five weightings of the unseen panel:
  - registered: 0.50 * WDF + 0.50 * DFF  (pre-registered primary endpoint U)
  - equal4:     0.25 * WDF + 0.75 * DFF  (= 1/4 each of WDF, DFF-Inpaint, DFF-Swap, DFF-T2I)
  - dff_only:   1.00 * DFF               (= 1/3 each of the three DeepFakeFace subsets)
  - wdf_only:   1.00 * WDF               (immune to any DFF/IMDB-WIKI vs. Celeb-DF identity overlap)
  - t2i_only:   1.00 * DFF_text2img      (hardest unseen generator family)

Also summarizes seed-0 S1 (15 methods), task orders S2/S3, Perception Encoder (PE), and the 9-update stream.
Writes results/reweight_audit.json.
"""

import json
from pathlib import Path

import numpy as np
from scipy.stats import ttest_rel

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"

METHODS_5 = ["seq", "lwf", "featkd", "realkd", "featkd_lwf", "realkd_lwf", "gpl"]
PAIRS_5 = [
    ("S-H1", "realkd_lwf", "lwf"),
    ("S-H2", "realkd_lwf", "seq"),
    ("S-H3", "realkd", "featkd"),
    ("S-H4", "realkd_lwf", "featkd_lwf"),
    ("S-H5", "realkd_lwf", "gpl"),
]


def holm(pv: dict[str, float]) -> dict[str, float]:
    order = sorted(pv, key=pv.get)
    out = {}
    for i, k in enumerate(order):
        out[k] = float(min(1.0, max(pv[j] * (len(order) - n) for n, j in enumerate(order[: i + 1]))))
    return out


def score_scheme(rec: dict, scheme: str) -> float:
    if scheme == "registered":
        return float(rec["U"])
    if scheme == "equal4":
        return float(0.25 * rec["WDF"] + 0.75 * rec["DFF"])
    if scheme == "dff_only":
        return float(rec["DFF"])
    if scheme == "wdf_only":
        return float(rec["WDF"])
    if scheme == "t2i_only":
        return float(rec["DFF_text2img"])
    raise ValueError(scheme)


def main():
    j1 = json.load(open(RES / "j1_summary.json"))
    j3 = json.load(open(RES / "j3_summary.json"))

    base_rec = j1["S1"]["none"]
    schemes = ["registered", "equal4", "dff_only", "wdf_only", "t2i_only"]
    out = {"five_seed_S1": {}, "seed0_S1": {}, "replications": {}}

    for sc in schemes:
        base_v = score_scheme(base_rec, sc)
        per_m, raw_vals = {}, {}
        for m in METHODS_5:
            vs = [score_scheme(j3["S"]["per_seed"][m][str(s)], sc) for s in range(5)]
            raw_vals[m] = vs
            mu, sd = float(np.mean(vs)), float(np.std(vs, ddof=1))
            per_m[m] = {"mean": mu, "sd": sd, "delta_vs_base": mu - base_v, "seeds": vs}
        pvs, tests = {}, {}
        for name, a, b in PAIRS_5:
            diffs = [x - y for x, y in zip(raw_vals[a], raw_vals[b])]
            p = float(ttest_rel(raw_vals[a], raw_vals[b], alternative="greater").pvalue)
            pvs[name] = p
            tests[name] = {
                "a": a,
                "b": b,
                "mean_diff": float(np.mean(diffs)),
                "sd_diff": float(np.std(diffs, ddof=1)),
                "n_pos": int(sum(d > 0 for d in diffs)),
                "p": p,
            }
        adj = holm(pvs)
        for name in tests:
            tests[name]["p_holm"] = adj[name]
            tests[name]["significant_005"] = bool(tests[name]["mean_diff"] > 0 and adj[name] < 0.05)
        out["five_seed_S1"][sc] = {"base": base_v, "methods": per_m, "tests": tests}

    s1_all = dict(j1["S1"])
    s1_all["gpl"] = j3["G"]["metrics"]["S1"]["gpl"]
    for m, rec in s1_all.items():
        out["seed0_S1"][m] = {sc: score_scheme(rec, sc) for sc in schemes}

    for setting, block in [
        ("S2", j1["replication"]["S2"]["metrics"] | {"gpl": j3["G"]["metrics"]["S2"]["gpl"]}),
        ("S3", j1["replication"]["S3"]["metrics"] | {"gpl": j3["G"]["metrics"]["S3"]["gpl"]}),
        ("PE", j1["replication"]["PE"]["metrics"] | {"gpl": j3["G"]["metrics"]["PE"]["gpl"]}),
        ("Long9", j3["L"]["metrics"]),
    ]:
        out["replications"][setting] = {
            m: {sc: score_scheme(rec, sc) for sc in schemes} for m, rec in block.items()
        }

    out_path = RES / "reweight_audit.json"
    json.dump(out, open(out_path, "w"), indent=2)
    print(f"Wrote {out_path}")

    for sc in schemes:
        b = out["five_seed_S1"][sc]
        print(f"\n=== {sc} (base={b['base']:.2f}) ===")
        for m in METHODS_5:
            r = b["methods"][m]
            print(f"  {m:11s}: {r['mean']:.2f} ± {r['sd']:.2f}  (Δbase {r['delta_vs_base']:+.2f})")
        for name, t in b["tests"].items():
            sig = "*" if t["significant_005"] else "ns"
            print(f"    {name} ({t['a']}>{t['b']}): {t['mean_diff']:+.2f}±{t['sd_diff']:.2f} ({t['n_pos']}/5) p_H={t['p_holm']:.4f} [{sig}]")


if __name__ == "__main__":
    main()
