"""WiSE-FT weight-space interpolation baseline (Wortsman et al., CVPR 2022) for continual GenD.

Interpolates all trainable parameters (LayerNorm affine weights/biases + linear classification head)
between the base checkpoint theta_base and an updated checkpoint theta_upd:

    theta(alpha) = (1 - alpha) * theta_base + alpha * theta_upd

Usage:
  1) CPU self-check without datasets (verifies exact tensor interpolation on demo/weights):
       python experiments/wise_ft.py --verify-demo
  2) Full evaluation once datasets + third_party/GenD are available:
       python experiments/wise_ft.py --init /path/to/best_mAP.ckpt \
           --run-dir runs/c1/seq_seed0 --eval-role dev --alphas 0,0.25,0.5,0.75,1.0 \
           --out analysis_wiseft/seq_seed0_dev.json
     Add --panel to score the sealed unseen panel (for test role only) and --stagewise to
     interpolate every intermediate stage checkpoint (after_DFDCP.pt, after_DFD.pt, after_CDF.pt)
     for matched immediate-gain selection.
"""

import argparse
import json
from pathlib import Path

import torch


def load_trainable(path: Path) -> dict[str, torch.Tensor]:
    sd = torch.load(path, map_location="cpu", weights_only=True)
    if "state_dict" in sd:
        sd = sd["state_dict"]
    return sd


def interpolate_state(
    base_sd: dict[str, torch.Tensor],
    upd_sd: dict[str, torch.Tensor],
    alpha: float,
) -> dict[str, torch.Tensor]:
    if set(base_sd) != set(upd_sd):
        missing = set(base_sd) ^ set(upd_sd)
        raise ValueError(f"State dict key mismatch: {sorted(missing)[:5]}")
    out = {}
    for k in base_sd:
        b = base_sd[k].double()
        u = upd_sd[k].double()
        if b.shape != u.shape:
            raise ValueError(f"Shape mismatch on {k}: {b.shape} vs {u.shape}")
        out[k] = ((1.0 - alpha) * b + alpha * u).to(base_sd[k].dtype)
    return out


def verify_demo(alphas: list[float]) -> None:
    root = Path(__file__).resolve().parent.parent
    base_path = root / "demo" / "weights" / "gend_base_trainable.pt"
    seq_path = root / "demo" / "weights" / "seq_ft_after_stream.pt"
    base_sd = load_trainable(base_path)
    seq_sd = load_trainable(seq_path)

    full_l2 = sum((seq_sd[k].double() - base_sd[k].double()).pow(2).sum().item() for k in base_sd) ** 0.5
    w0 = base_sd["model.linear.weight"].double()
    w1 = seq_sd["model.linear.weight"].double()
    b0 = base_sd["model.linear.bias"].double()
    b1 = seq_sd["model.linear.bias"].double()
    dw_full = (w1[1] - w1[0]) - (w0[1] - w0[0])
    dc_full = abs(((b1[1] - b1[0]) - (b0[1] - b0[0])).item())

    print(f"Verified {len(base_sd)} shared trainable tensors between {base_path.name} and {seq_path.name}")
    print("alpha\tl2_from_base\tratio_to_full\thead_dw_norm\thead_abs_dc")
    for a in alphas:
        inter = interpolate_state(base_sd, seq_sd, a)
        if a == 0.0:
            assert all(torch.equal(inter[k], base_sd[k]) for k in base_sd), "alpha=0 must equal base exactly"
        if a == 1.0:
            assert all(torch.equal(inter[k], seq_sd[k]) for k in seq_sd), "alpha=1 must equal updated exactly"
        l2 = sum((inter[k].double() - base_sd[k].double()).pow(2).sum().item() for k in base_sd) ** 0.5
        wi = inter["model.linear.weight"].double()
        bi = inter["model.linear.bias"].double()
        dw = ((wi[1] - wi[0]) - (w0[1] - w0[0])).norm().item()
        dc = abs(((bi[1] - bi[0]) - (b0[1] - b0[0])).item())
        assert abs(l2 - a * full_l2) < 1e-4, f"Non-linear L2 drift at alpha={a}"
        assert abs(dw - a * dw_full.norm().item()) < 1e-4, f"Non-linear head norm at alpha={a}"
        assert abs(dc - a * dc_full) < 1e-4, f"Non-linear head bias at alpha={a}"
        print(f"{a:.2f}\t{l2:.6f}\t{l2 / full_l2:.6f}\t{dw:.6f}\t{dc:.6f}")
    print("WiSE-FT demo tensor interpolation checks PASSED.")


def evaluate_run(args, alphas: list[float]) -> None:
    import numpy as np
    from common import load_model, load_registration, load_trainable_state, score, score_panel, trainable_state, videos

    reg = load_registration()
    stream = args.stream.split(",")
    model = load_model(args.init)
    base_sd = trainable_state(model)
    run_dir = Path(args.run_dir)
    stage_tokens = stream[1:] if args.stagewise else [stream[-1]]
    stage_sds = {tok: load_trainable(run_dir / f"after_{tok}.pt") for tok in stage_tokens}

    results = {"init": args.init, "run_dir": str(run_dir), "stream": stream, "eval_role": args.eval_role, "alphas": {}}
    base_eval = None
    if args.stagewise:
        load_trainable_state(model, base_sd)
        base_eval = {t: score(model, videos(reg, t, args.eval_role)) for t in stream}
    for a in alphas:
        entry = {"stages": {}}
        if args.stagewise:
            entry["stages"][stream[0]] = base_eval
            for tok in stage_tokens:
                if a == 0.0:
                    entry["stages"][tok] = base_eval
                    continue
                inter = interpolate_state(base_sd, stage_sds[tok], a)
                load_trainable_state(model, inter)
                entry["stages"][tok] = {t: score(model, videos(reg, t, args.eval_role)) for t in stream}
            if a == 0.0:
                load_trainable_state(model, base_sd)
            A = np.array([[entry["stages"][tok][t]["auroc"] for t in stream] for tok in stream]) * 100
            entry["AA"] = float(A[-1].mean())
            entry["AF"] = float(np.mean([A[j:-1, j].max() - A[-1, j] for j in range(len(stream) - 1)]))
            entry["gain"] = float(np.mean([A[j, j] - A[j - 1, j] for j in range(1, len(stream))]))
            entry["FF_acc"] = float(entry["stages"][stream[-1]]["FF"]["acc@0.5"] * 100)
        else:
            tok = stream[-1]
            inter = interpolate_state(base_sd, stage_sds[tok], a)
            load_trainable_state(model, inter)
            entry["stages"][tok] = {t: score(model, videos(reg, t, args.eval_role)) for t in stream}
            entry["AA"] = float(np.mean([entry["stages"][tok][t]["auroc"] * 100 for t in stream]))
            entry["FF_acc"] = float(entry["stages"][tok]["FF"]["acc@0.5"] * 100)
        if args.panel:
            panel_res, panel_preds = score_panel(model)
            entry["panel"] = panel_res
            if args.out:
                pred_path = Path(args.out).with_suffix(f".alpha{a:.2f}.panel_preds.json")
                pred_path.parent.mkdir(parents=True, exist_ok=True)
                json.dump(panel_preds, open(pred_path, "w"))
        results["alphas"][f"{a:.2f}"] = entry
        u_str = f"  U={entry['panel']['U']['auroc']*100:.2f}" if args.panel else ""
        g_str = f"  gain={entry['gain']:+.2f}" if args.stagewise else ""
        print(f"alpha={a:.2f}  AA={entry['AA']:.2f}{g_str}  FF_acc={entry['FF_acc']:.1f}{u_str}", flush=True)

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        json.dump(results, open(out_path, "w"), indent=2)
        print(f"Wrote {out_path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--verify-demo", action="store_true", help="Run CPU tensor verification on demo/weights (no dataset needed)")
    ap.add_argument("--init", default=None, help="Base GenD checkpoint path or HF repo id")
    ap.add_argument("--run-dir", default=None, help="Directory with after_<TASK>.pt checkpoints")
    ap.add_argument("--stream", default="FF,DFDCP,DFD,CDF")
    ap.add_argument("--eval-role", default="dev", choices=["dev", "test"])
    ap.add_argument("--alphas", default="0,0.25,0.5,0.75,1.0")
    ap.add_argument("--stagewise", action="store_true", help="Interpolate every intermediate stage checkpoint to compute gain/AF")
    ap.add_argument("--panel", action="store_true", help="Score sealed unseen panel (use only for locked test evaluation)")
    ap.add_argument("--out", default=None, help="Optional JSON output path")
    args = ap.parse_args()
    alphas = [float(x) for x in args.alphas.split(",")]
    if args.verify_demo:
        verify_demo(alphas)
    else:
        if not (args.init and args.run_dir):
            ap.error("--init and --run-dir are required unless --verify-demo is set")
        evaluate_run(args, alphas)


if __name__ == "__main__":
    main()
