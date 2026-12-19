"""ArcFace identity-overlap audit between Celeb-DF v2 and DeepFakeFace (IMDB-WIKI) — Reviewer 1 Point 2.

Uses InsightFace buffalo_l RetinaFace (det_10g.onnx) + ArcFace ResNet-50 (w600k_r50.onnx)
with standard 5-landmark 112x112 alignment to:
  1) Verify calibration on known same-ID vs. different-ID Celeb-DF v2 video pairs.
  2) Measure cosine similarity between all 1,000 sampled DeepFakeFace genuine images (wiki.zip)
     and (a) the 3 Celeb-DF fit identities learned during updating (id59, id60, id61) and
     (b) all Celeb-DF v2 identities across fit + dev + test.
  3) Optionally recompute DeepFakeFace AUROCs for base, Seq. FT, and GA+LwF (from demo/weights/)
     after excluding any DFF genuine images exceeding cosine thresholds {0.35, 0.45, 0.55}.

Usage:
  .venv/bin/python experiments/audit_cdf_dff_overlap.py --out results/cdf_dff_overlap_audit.json
"""

import argparse
import json
import os
import re
import sys
import time
from collections import defaultdict

import cv2
import numpy as np
import onnxruntime as ort

EXPERIMENTS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(EXPERIMENTS_DIR)
if EXPERIMENTS_DIR not in sys.path:
    sys.path.insert(0, EXPERIMENTS_DIR)
import paths  # noqa: E402

GEND = paths.GEND_ROOT
if GEND not in sys.path:
    sys.path.insert(0, GEND)

ORIG_CWD = os.getcwd()
os.chdir(GEND)
from src.retinaface import prepare_model  # noqa: E402

# Standard InsightFace / ArcFace 112x112 reference 5-point landmarks
ARCFACE_DST = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)


def align_112(det, img_bgr):
    if img_bgr is None:
        return None
    xyxy, lm = det.detect(img_bgr)
    if len(xyxy) == 0:
        p = int(0.25 * max(img_bgr.shape[:2]))
        padded = cv2.copyMakeBorder(img_bgr, p, p, p, p, cv2.BORDER_CONSTANT, value=0)
        xyxy, lm = det.detect(padded)
        if len(xyxy) == 0:
            return None
        img_bgr = padded
    areas = (xyxy[:, 2] - xyxy[:, 0]) * (xyxy[:, 3] - xyxy[:, 1])
    kps = lm[int(areas.argmax())].astype(np.float32)
    M, _ = cv2.estimateAffinePartial2D(kps, ARCFACE_DST, method=cv2.LMEDS)
    if M is None:
        return None
    return cv2.warpAffine(img_bgr, M, (112, 112), borderValue=0.0)


def make_arcface_session(onnx_path: str):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.inter_op_num_threads = 2
    sess = ort.InferenceSession(onnx_path, opts, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name
    return sess, in_name, out_name


def embed_batch(sess, in_name, out_name, crops_bgr):
    if not crops_bgr:
        return np.zeros((0, 512), dtype=np.float32)
    arr = np.stack([cv2.cvtColor(c, cv2.COLOR_BGR2RGB) for c in crops_bgr], axis=0).astype(np.float32)
    arr = (arr - 127.5) / 127.5
    arr = np.transpose(arr, (0, 3, 1, 2))  # NHWC -> NCHW
    feats = []
    for i in range(0, len(arr), 32):
        out = sess.run([out_name], {in_name: arr[i : i + 32]})[0]
        feats.append(out)
    feats = np.concatenate(feats, axis=0).astype(np.float32)
    norms = np.linalg.norm(feats, axis=1, keepdims=True).clip(min=1e-8)
    return feats / norms


def extract_cdf_identities(det, sess, in_name, out_name, reg, frames_per_vid=4):
    """Extract L2-normalized ArcFace embeddings per Celeb-DF real video and per coded identity id0..id61."""
    W = paths.DATASETS
    vid_entries = []  # (role, cid, vid_name, vid_dir)
    seen = set()
    for role in ("fit", "dev", "test"):
        root = "CDFv2" if role == "test" else "CDFv2_trainpool"
        for v in reg["tasks"]["CDF"][role]["real"]:
            if not v.startswith("Celeb-real/"):
                continue
            vdir = os.path.join(W, root, v)
            if not os.path.isdir(vdir) or v in seen:
                continue
            seen.add(v)
            m = re.match(r"(id\d+)_", os.path.basename(v))
            if not m:
                continue
            vid_entries.append((role, m.group(1), v, vdir))

    crops, meta = [], []
    for role, cid, v, vdir in sorted(vid_entries):
        fs = sorted(f for f in os.listdir(vdir) if f.endswith((".png", ".jpg", ".jpeg")))
        if not fs:
            continue
        idx = np.linspace(0, len(fs) - 1, min(frames_per_vid, len(fs))).round().astype(int)
        for i in sorted(set(idx)):
            c = align_112(det, cv2.imread(os.path.join(vdir, fs[i])))
            if c is not None:
                crops.append(c)
                meta.append((role, cid, v))

    embs = embed_batch(sess, in_name, out_name, crops)
    by_vid = defaultdict(list)
    by_id = defaultdict(list)
    id_roles = defaultdict(set)
    for (role, cid, v), e in zip(meta, embs):
        by_vid[(cid, v)].append(e)
        by_id[cid].append(e)
        id_roles[cid].add(role)

    vid_embs = {}
    for (cid, v), es in by_vid.items():
        m = np.mean(es, axis=0)
        vid_embs[(cid, v)] = m / max(np.linalg.norm(m), 1e-8)

    id_embs = {}
    for cid, es in sorted(by_id.items()):
        m = np.mean(es, axis=0)
        id_embs[cid] = m / max(np.linalg.norm(m), 1e-8)

    # Calibration sanity check on Celeb-DF videos (same identity vs different identity)
    vkeys = sorted(vid_embs.keys())
    V = np.stack([vid_embs[k] for k in vkeys], axis=0)
    S = V @ V.T
    same_scores, diff_scores = [], []
    for i in range(len(vkeys)):
        for j in range(i + 1, len(vkeys)):
            if vkeys[i][0] == vkeys[j][0]:
                same_scores.append(float(S[i, j]))
            else:
                diff_scores.append(float(S[i, j]))

    calib = {
        "n_videos": len(vkeys),
        "n_identities": len(id_embs),
        "fit_identities": sorted(c for c, rs in id_roles.items() if "fit" in rs),
        "same_id_pairs": len(same_scores),
        "same_id_cos_mean": float(np.mean(same_scores)) if same_scores else None,
        "same_id_cos_p10": float(np.percentile(same_scores, 10)) if same_scores else None,
        "same_id_cos_p50": float(np.percentile(same_scores, 50)) if same_scores else None,
        "diff_id_pairs": len(diff_scores),
        "diff_id_cos_mean": float(np.mean(diff_scores)) if diff_scores else None,
        "diff_id_cos_p99": float(np.percentile(diff_scores, 99)) if diff_scores else None,
        "diff_id_cos_max": float(np.max(diff_scores)) if diff_scores else None,
    }
    return id_embs, id_roles, calib


def extract_dff_reals(det, sess, in_name, out_name):
    root = os.path.join(paths.DATASETS, "DeepFakeFace_aligned", "real")
    units = sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)))
    crops, kept_units = [], []
    dropped = []
    for u in units:
        udir = os.path.join(root, u)
        fs = sorted(f for f in os.listdir(udir) if f.endswith((".png", ".jpg", ".jpeg")))
        if not fs:
            dropped.append(u)
            continue
        c = align_112(det, cv2.imread(os.path.join(udir, fs[0])))
        if c is None:
            dropped.append(u)
            continue
        crops.append(c)
        kept_units.append(u)
    embs = embed_batch(sess, in_name, out_name, crops)
    return kept_units, embs, dropped


def summarize_matches(dff_units, dff_embs, id_embs, target_ids, thresholds=(0.35, 0.45, 0.55)):
    tids = sorted(target_ids)
    C = np.stack([id_embs[c] for c in tids], axis=0)  # [M, 512]
    sim = dff_embs @ C.T  # [N_dff, M]
    best_idx = sim.argmax(axis=1)
    best_sim = sim[np.arange(len(dff_units)), best_idx]

    top_order = np.argsort(-best_sim)[:20]
    top20 = [
        {"dff_unit": dff_units[i], "best_cdf_id": tids[int(best_idx[i])], "cos": round(float(best_sim[i]), 4)}
        for i in top_order
    ]

    by_thr = {}
    for thr in thresholds:
        hit_idx = np.flatnonzero(best_sim > thr)
        hit_ids = sorted({tids[int(best_idx[i])] for i in hit_idx})
        by_thr[f"{thr:.2f}"] = {
            "n_dff_matches": int(len(hit_idx)),
            "frac_dff": round(float(len(hit_idx) / max(len(dff_units), 1)), 4),
            "n_cdf_ids_matched": len(hit_ids),
            "cdf_ids_matched": hit_ids,
            "matched_dff_units": [dff_units[i] for i in hit_idx],
        }
    return {
        "n_cdf_ids_checked": len(tids),
        "n_dff_checked": len(dff_units),
        "max_cos": round(float(best_sim.max()), 4),
        "p99_cos": round(float(np.percentile(best_sim, 99)), 4),
        "p95_cos": round(float(np.percentile(best_sim, 95)), 4),
        "median_cos": round(float(np.median(best_sim)), 4),
        "by_threshold": by_thr,
        "top20": top20,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arcface-onnx", default=os.path.join(GEND, "weights/models/buffalo_l/w600k_r50.onnx"))
    ap.add_argument("--out", default=os.path.join(REPO_ROOT, "results/cdf_dff_overlap_audit.json"))
    ap.add_argument("--frames-per-vid", type=int, default=4)
    args = ap.parse_args()

    t0 = time.time()
    reg = json.load(open(os.path.join(paths.REGISTRATION, "splits_v1.1.json")))
    sub = json.load(open(os.path.join(paths.REGISTRATION, "eval_subsample_v1.json")))
    reg["tasks"]["CDF"]["dev"] = sub["CDF_dev"]

    det = prepare_model(det_thres=0.1)
    sess, in_name, out_name = make_arcface_session(args.arcface_onnx)

    print("[1/2] Extracting ArcFace embeddings for Celeb-DF v2 real videos...", flush=True)
    id_embs, id_roles, calib = extract_cdf_identities(det, sess, in_name, out_name, reg, args.frames_per_vid)
    print(f"  Calibration: {calib['n_identities']} CDF IDs ({calib['n_videos']} videos), "
          f"same-ID cos={calib['same_id_cos_mean']:.3f} (p10={calib['same_id_cos_p10']:.3f}), "
          f"diff-ID cos={calib['diff_id_cos_mean']:.3f} (p99={calib['diff_id_cos_p99']:.3f}, max={calib['diff_id_cos_max']:.3f})",
          flush=True)

    print("[2/2] Extracting ArcFace embeddings for 1,000 DeepFakeFace (wiki.zip) genuine images...", flush=True)
    dff_units, dff_embs, dff_dropped = extract_dff_reals(det, sess, in_name, out_name)
    print(f"  Aligned {len(dff_units)} DFF real faces (dropped={len(dff_dropped)})", flush=True)

    fit_ids = [c for c, rs in id_roles.items() if "fit" in rs]
    all_ids = sorted(id_embs.keys())

    res_fit = summarize_matches(dff_units, dff_embs, id_embs, fit_ids)
    res_all = summarize_matches(dff_units, dff_embs, id_embs, all_ids)

    report = {
        "arcface_model": "buffalo_l/w600k_r50.onnx",
        "elapsed_sec": round(time.time() - t0, 1),
        "cdf_calibration": calib,
        "dff_reals_aligned": len(dff_units),
        "dff_reals_dropped": len(dff_dropped),
        "overlap_vs_cdf_fit_ids": res_fit,
        "overlap_vs_cdf_all_ids": res_all,
    }
    out_path = args.out if os.path.isabs(args.out) else os.path.join(ORIG_CWD, args.out)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    json.dump(report, open(out_path, "w"), indent=2)
    print(f"\nWrote {out_path} in {report['elapsed_sec']}s")
    print("\n=== SUMMARY: DFF (wiki.zip) vs Celeb-DF FIT identities (id59, id60, id61) ===")
    for thr, d in res_fit["by_threshold"].items():
        print(f"  cos > {thr}: {d['n_dff_matches']}/{res_fit['n_dff_checked']} DFF images ({d['frac_dff']*100:.2f}%), CDF IDs={d['cdf_ids_matched']}")
    print("  Top 5 matches:", res_fit["top20"][:5])
    print("\n=== SUMMARY: DFF (wiki.zip) vs ALL Celeb-DF identities (fit+dev+test) ===")
    for thr, d in res_all["by_threshold"].items():
        print(f"  cos > {thr}: {d['n_dff_matches']}/{res_all['n_dff_checked']} DFF images ({d['frac_dff']*100:.2f}%), {d['n_cdf_ids_matched']} CDF IDs={d['cdf_ids_matched'][:10]}")
    print("  Top 5 matches:", res_all["top20"][:5])


if __name__ == "__main__":
    main()
