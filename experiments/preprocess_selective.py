"""Selective, disk-safe, resumable GenD-identical RetinaFace preprocessing for the IEEE Access revision.

Processes ONLY the videos/clips referenced in experiments/registration/splits_v1.1.json +
eval_subsample_v1.json (plus DF40 candidate zips for R1 Point 1), streaming directly from
~/Desktop/*.zip archives so 36+ GB of zip files never need to be unpacked onto disk.

Exact GenD detector settings preserved:
  - RetinaFace det_thres=0.1, nms_thresh=0.4
  - align_face(..., scale=1.3, target_size=None)
  - Video frame selection: mode="at_least", num_frames=32 (exact detector.process_video)
  - FF++ and DFD fakes produce BOTH mask-guided crops (FF/, DFD_masked/) and label-independent
    largest-face crops (FF_largest/, DFD_largest/) for R1 Point 6 (--crop-mode largest).

Usage:
  cd third_party/GenD
  PYTHONPATH=../../experiments ../../.venv/bin/python ../../experiments/preprocess_selective.py \
      --datasets dfdcp,cdf,dfd,ff,df40 --workers 6
"""

import argparse
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed

import cv2
import numpy as np

# Ensure experiments/ and third_party/GenD/ are importable regardless of cwd
EXPERIMENTS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(EXPERIMENTS_DIR)
if EXPERIMENTS_DIR not in sys.path:
    sys.path.insert(0, EXPERIMENTS_DIR)
import paths  # noqa: E402

GEND = paths.GEND_ROOT
if GEND not in sys.path:
    sys.path.insert(0, GEND)

os.chdir(GEND)  # detector / prepare_model resolve weights/models/buffalo_l/det_10g.onnx relative to GEND
from detector import align_face, process_video  # noqa: E402
from src.retinaface import prepare_model  # noqa: E402

OUT = paths.DATASETS
FFO = os.path.join(paths.RAW_DATA, "FaceForensics_official")
DESKTOP = os.path.expanduser("~/Desktop")

FF_SRC_MAP = {
    "real": ("original_sequences/youtube/c23/videos", None),
    "DF": ("manipulated_sequences/Deepfakes/c23/videos", "manipulated_sequences/Deepfakes/masks/videos"),
    "F2F": ("manipulated_sequences/Face2Face/c23/videos", "manipulated_sequences/Face2Face/masks/videos"),
    "FS": ("manipulated_sequences/FaceSwap/c23/videos", "manipulated_sequences/FaceSwap/masks/videos"),
    "NT": ("manipulated_sequences/NeuralTextures/c23/videos", "manipulated_sequences/NeuralTextures/masks/videos"),
    "FSh": ("manipulated_sequences/FaceShifter/c23/videos", None),
}


def load_reg():
    reg = json.load(open(os.path.join(paths.REGISTRATION, "splits_v1.1.json")))
    sub = json.load(open(os.path.join(paths.REGISTRATION, "eval_subsample_v1.json")))
    reg["tasks"]["CDF"]["dev"] = sub["CDF_dev"]
    return reg


def is_done_dir(path: str) -> bool:
    return os.path.isdir(path) and any(f.endswith((".png", ".jpg", ".jpeg")) for f in os.listdir(path))


def align_bgr(model, img, pad_fallback=True):
    if img is None:
        return None
    xyxy, lm = model.detect(img)
    if len(xyxy) == 0 and pad_fallback:
        p = int(0.25 * max(img.shape[:2]))
        padded = cv2.copyMakeBorder(img, p, p, p, p, cv2.BORDER_CONSTANT, value=0)
        xyxy, lm = model.detect(padded)
        if len(xyxy) == 0:
            return None
        img = padded
    elif len(xyxy) == 0:
        return None
    areas = (xyxy[:, 2] - xyxy[:, 0]) * (xyxy[:, 3] - xyxy[:, 1])
    return align_face(img, lm[int(areas.argmax())], target_size=None, scale=1.3)[0]


def make_model_pool(n_workers: int):
    # One RetinaFace ONNX session per worker avoids thread contention on session state
    return [prepare_model(det_thres=0.1) for _ in range(max(1, n_workers))]


def run_parallel(items, fn, workers: int, label: str, zip_path: str | None = None):
    t0 = time.time()
    n = len(items)
    if n == 0:
        print(f"[{label}] 0 items (nothing to do)", flush=True)
        return
    models = make_model_pool(workers)
    done = 0
    ok = 0
    skipped = 0
    failed = 0

    def worker_chunk(wid, chunk):
        m = models[wid]
        z = zipfile.ZipFile(zip_path) if zip_path else None
        res = []
        try:
            for idx, item in enumerate(chunk, 1):
                if idx % 10 == 1 and shutil.disk_usage(OUT).free < 4 * (1024 ** 3):
                    print(f"[{label} w{wid}] STOP: free disk space < 4 GiB safety guard!", flush=True)
                    res.append("disk_stop")
                    break
                st = fn(m, item, z) if zip_path else fn(m, item)
                res.append(st)
                if idx % 100 == 0:
                    free_g = shutil.disk_usage(OUT).free / (1024 ** 3)
                    print(f"[{label} w{wid}] {idx}/{len(chunk)} ({(time.time()-t0)/60:.1f} min, free={free_g:.1f} GiB)", flush=True)
        finally:
            if z is not None:
                z.close()
        return res

    # Round-robin partition for balanced work across worker-owned models
    chunks = [items[i::workers] for i in range(workers)]
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(worker_chunk, i, c) for i, c in enumerate(chunks) if c]
        for fut in as_completed(futs):
            for status in fut.result():
                if status == "disk_stop":
                    print(f"[{label}] ABORTED due to < 4 GiB free disk space. Free up space and re-run to resume!", flush=True)
                    sys.exit(2)
                done += 1
                if status == "skip":
                    skipped += 1
                elif status == "ok":
                    ok += 1
                else:
                    failed += 1
    dt = (time.time() - t0) / 60.0
    print(f"[{label}] complete: {done}/{n} (new={ok}, skip={skipped}, fail={failed}) in {dt:.1f} min", flush=True)


# ----------------------------------------------------------------------------- 1. DFDC-P (stream from DFDCP.zip)

def prep_dfdcp(reg, workers: int):
    zp = os.path.join(DESKTOP, "DFDCP.zip")
    assert os.path.isfile(zp), f"Missing {zp}"
    src_to_zip = {"real": "original_videos", "method_A": "method_A", "method_B": "method_B"}

    # Build wanted clip -> (zip_prefix, out_dir)
    wanted = {}
    for role in ("fit", "dev", "test"):
        split_dir = "DFDCP_test_aligned" if role == "test" else "DFDCP_train_aligned"
        for cls in ("real", "fake"):
            for vid in reg["tasks"]["DFDCP"][role][cls]:
                src, clip = vid.split("/", 1)
                prefix = f"{src_to_zip[src]}/frames/{clip}/"
                out_dir = os.path.join(OUT, split_dir, src, clip)
                wanted[prefix] = out_dir

    # Index frames inside zip in one fast pass
    clip_frames = {}
    with zipfile.ZipFile(zp) as z:
        for name in z.namelist():
            if not name.endswith((".png", ".jpg", ".jpeg")):
                continue
            prefix = name.rsplit("/", 1)[0] + "/"
            if prefix in wanted:
                clip_frames.setdefault(prefix, []).append(name)

    todo = [(wanted[p], sorted(fs)) for p, fs in sorted(clip_frames.items())]
    print(f"[DFDCP] matched {len(todo)}/{len(wanted)} split clips inside DFDCP.zip", flush=True)

    def handle(model, item, z):
        out_dir, znames = item
        if is_done_dir(out_dir):
            return "skip"
        tmp_dir = out_dir + ".tmp"
        shutil.rmtree(tmp_dir, ignore_errors=True)
        os.makedirs(tmp_dir, exist_ok=True)
        n_ok = 0
        for zn in znames:
            buf = np.frombuffer(z.read(zn), np.uint8)
            img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            face = align_bgr(model, img, pad_fallback=False)  # exact match to preprocess_dfdcp.py
            if face is not None:
                cv2.imwrite(os.path.join(tmp_dir, os.path.basename(zn)), face)
                n_ok += 1
        if n_ok == 0:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            return "fail"
        os.replace(tmp_dir, out_dir)
        return "ok"

    run_parallel(todo, handle, workers, "DFDCP", zip_path=zp)


# ----------------------------------------------------------------------------- 2. Celeb-DF v2 (stream from Celeb-DF-v2.zip)

def prep_cdf(reg, workers: int):
    zp = os.path.join(DESKTOP, "Celeb-DF-v2.zip")
    assert os.path.isfile(zp), f"Missing {zp}"

    todo = []
    seen = set()
    for role in ("fit", "dev", "test"):
        root = "CDFv2" if role == "test" else "CDFv2_trainpool"
        for cls in ("real", "fake"):
            for vid in reg["tasks"]["CDF"][role][cls]:
                key = (root, vid)
                if key in seen:
                    continue
                seen.add(key)
                zname = f"{vid}.mp4"
                out_dir = os.path.join(OUT, root, vid)
                todo.append((zname, out_dir))

    print(f"[CDF] queued {len(todo)} split videos from Celeb-DF-v2.zip (fit+dev_sub+test)", flush=True)

    def handle(model, item, z):
        zname, out_dir = item
        if is_done_dir(out_dir):
            return "skip"
        tmp_fd, tmp_path = tempfile.mkstemp(suffix=".mp4")
        os.close(tmp_fd)
        try:
            with open(tmp_path, "wb") as dst:
                dst.write(z.read(zname))
            process_video(
                tmp_path, out_dir, None, model,
                scale=1.3, target_size=None, num_frames=32, mode="at_least",
                skip_processed_videos=True,
            )
            return "ok" if is_done_dir(out_dir) else "fail"
        except Exception as e:
            print(f"[CDF] ERROR {zname}: {e}", flush=True)
            return "fail"
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    run_parallel(todo, handle, workers, "CDF", zip_path=zp)


# ----------------------------------------------------------------------------- 3. DFD (remux needed masks + masked & largest-face)

def prep_dfd(reg, workers: int, do_largest: bool = True):
    ff_bin = shutil.which("ffmpeg")
    assert ff_bin, "ffmpeg not found in PATH"
    mask_src_dir = os.path.join(FFO, "manipulated_sequences/DeepFakeDetection/masks/videos")
    mask_remux_dir = os.path.join(FFO, "manipulated_sequences/DeepFakeDetection/masks/videos_remux")
    os.makedirs(mask_remux_dir, exist_ok=True)

    real_vids, fake_vids = set(), set()
    for role in ("fit", "dev", "test"):
        for v in reg["tasks"]["DFD"][role]["real"]:
            real_vids.add(v.split("/", 1)[1])
        for v in reg["tasks"]["DFD"][role]["fake"]:
            fake_vids.add(v.split("/", 1)[1])

    # Step A: Lossless remux of ONLY the split fake masks
    to_remux = [v for v in sorted(fake_vids) if not os.path.isfile(os.path.join(mask_remux_dir, f"{v}.mp4"))]
    if to_remux:
        t0 = time.time()
        print(f"[DFD] remuxing {len(to_remux)} mask videos via ffmpeg -c copy...", flush=True)

        def remux_one(v):
            src = os.path.join(mask_src_dir, f"{v}.mp4")
            dst = os.path.join(mask_remux_dir, f"{v}.mp4")
            tmp = dst + ".tmp.mp4"
            rc = subprocess.call([ff_bin, "-loglevel", "error", "-y", "-i", src, "-c", "copy", "-map", "0", "-movflags", "faststart", tmp])
            if rc == 0:
                os.replace(tmp, dst)
            elif os.path.exists(tmp):
                os.remove(tmp)
            return rc

        with ThreadPoolExecutor(max_workers=8) as ex:
            rcs = list(ex.map(remux_one, to_remux))
        print(f"[DFD] remux done: {sum(r == 0 for r in rcs)}/{len(to_remux)} ok in {(time.time()-t0):.1f}s", flush=True)

    # Step B: Reals -> DFD_masked/real + symlink DFD_largest/real
    real_items = [
        (os.path.join(FFO, "original_sequences/actors/c23/videos", f"{v}.mp4"),
         os.path.join(OUT, "DFD_masked", "real", v), None)
        for v in sorted(real_vids)
    ]
    # Step C: Fakes -> DFD_masked/fake (with remuxed mask) + optionally DFD_largest/fake (no mask)
    fake_masked_items = [
        (os.path.join(FFO, "manipulated_sequences/DeepFakeDetection/c23/videos", f"{v}.mp4"),
         os.path.join(OUT, "DFD_masked", "fake", v),
         os.path.join(mask_remux_dir, f"{v}.mp4"))
        for v in sorted(fake_vids)
    ]
    fake_largest_items = [
        (os.path.join(FFO, "manipulated_sequences/DeepFakeDetection/c23/videos", f"{v}.mp4"),
         os.path.join(OUT, "DFD_largest", "fake", v), None)
        for v in sorted(fake_vids)
    ] if do_largest else []

    def handle_vid(model, item):
        src, out_dir, mpath = item
        if is_done_dir(out_dir):
            return "skip"
        try:
            process_video(
                src, out_dir, mpath, model,
                scale=1.3, target_size=None, num_frames=32, mode="at_least",
                skip_processed_videos=True,
            )
            return "ok" if is_done_dir(out_dir) else "fail"
        except Exception as e:
            print(f"[DFD] ERROR {src}: {e}", flush=True)
            return "fail"

    run_parallel(real_items, handle_vid, workers, "DFD-real")
    if do_largest:
        os.makedirs(os.path.join(OUT, "DFD_largest"), exist_ok=True)
        link = os.path.join(OUT, "DFD_largest", "real")
        if not os.path.lexists(link):
            os.symlink(os.path.join(OUT, "DFD_masked", "real"), link)
    run_parallel(fake_masked_items, handle_vid, workers, "DFD-fake-masked")
    if fake_largest_items:
        run_parallel(fake_largest_items, handle_vid, workers, "DFD-fake-largest")


# ----------------------------------------------------------------------------- 4. FF++ (dev + test + FSh + fit reals + sampled fit fakes)

def prep_ff(reg, workers: int, ff_fit_all: bool = False, do_largest: bool = True):
    want_vids = set()
    # Always include all dev, test, FSh_probe, and ALL 720 FF fit reals (also used as DF40 reals)
    for role in ("dev", "test"):
        for cls in ("real", "fake"):
            want_vids.update(reg["tasks"]["FF"][role][cls])
    want_vids.update(reg["tasks"]["FSh_probe"]["dev"]["fake"])
    want_vids.update(reg["tasks"]["FF"]["fit"]["real"])

    if ff_fit_all:
        want_vids.update(reg["tasks"]["FF"]["fit"]["fake"])
    else:
        # Include every FF fit fake drawn by EWC/GPL (1000+s, 100 fakes) across seeds 0..4
        fit_fakes = sorted(reg["tasks"]["FF"]["fit"]["fake"])
        for s in range(5):
            rng = random.Random(f"FF-{1000 + s}")
            want_vids.update(rng.sample(fit_fakes, min(100, len(fit_fakes))))

    largest_eval_fakes = set(reg["tasks"]["FF"]["dev"]["fake"]) | set(reg["tasks"]["FF"]["test"]["fake"])

    masked_items, largest_items = [], []
    for vid in sorted(want_vids):
        src_key, name = vid.split("/", 1)
        vrel, mrel = FF_SRC_MAP[src_key]
        vpath = os.path.join(FFO, vrel, f"{name}.mp4")
        mpath = os.path.join(FFO, mrel, f"{name}.mp4") if mrel else None
        masked_items.append((vpath, os.path.join(OUT, "FF", vid), mpath))
        if do_largest and src_key in ("DF", "F2F", "FS", "NT") and (ff_fit_all or vid in largest_eval_fakes):
            largest_items.append((vpath, os.path.join(OUT, "FF_largest", vid), None))

    print(f"[FF] queued {len(masked_items)} masked/real/FSh videos + {len(largest_items)} largest-face fake videos", flush=True)

    def handle_vid(model, item):
        src, out_dir, mpath = item
        if is_done_dir(out_dir):
            return "skip"
        try:
            process_video(
                src, out_dir, mpath, model,
                scale=1.3, target_size=None, num_frames=32, mode="at_least",
                skip_processed_videos=True,
            )
            return "ok" if is_done_dir(out_dir) else "fail"
        except Exception as e:
            print(f"[FF] ERROR {src}: {e}", flush=True)
            return "fail"

    run_parallel(masked_items, handle_vid, workers, "FF-masked")
    if largest_items:
        run_parallel(largest_items, handle_vid, workers, "FF-largest")


# ----------------------------------------------------------------------------- 5. DF40 (4 candidates streamed from Desktop zips)

def prep_df40(reg, workers: int, per_unit: int = 16):
    # Keep fit/dev/test fake units strictly disjoint (no shared source ID across roles).
    # For dev and test evaluation reals, use FF dev (140) and FF test (140) reals (never seen by
    # base FF++ training!); for fit reals, use FF fit reals matching the fit IDs.
    ff_dev_reals = list(reg["tasks"]["FF"]["dev"]["real"])
    ff_test_reals = list(reg["tasks"]["FF"]["test"]["real"])
    ff_fit_reals_set = {v.split("/")[1] for v in reg["tasks"]["FF"]["fit"]["real"]}

    splits_manifest = {
        "seed": 20261202,
        "per_unit_frames": per_unit,
        "note": "Fake units are partitioned strictly identity-disjoint across fit/dev/test; dev/test reals use unseen FF dev/test reals (never seen in FF++ base training).",
        "candidates": {},
    }

    for cand in ("pixart", "SiT", "sadtalker", "wav2lip"):
        zp = os.path.join(DESKTOP, f"{cand}.zip")
        if not os.path.isfile(zp):
            print(f"[DF40] skipping missing {zp}", flush=True)
            continue
        units = {}
        with zipfile.ZipFile(zp) as z:
            for name in z.namelist():
                if not name.endswith((".png", ".jpg", ".jpeg")):
                    continue
                unit_dir = name.rsplit("/", 1)[0]
                unit_name = unit_dir.rsplit("/", 1)[-1]
                units.setdefault(unit_name, []).append(name)

        # Group units by leading source ID so no source ID is split across roles
        by_src = {}
        for uname, flist in sorted(units.items()):
            src_id = uname.split("##")[0].split("_")[0]
            by_src.setdefault(src_id, []).append((uname, sorted(flist)))

        src_ids = sorted(by_src.keys())
        rng = random.Random(f"df40-{cand}-20261202")
        rng.shuffle(src_ids)
        n_fit = int(0.50 * len(src_ids))
        n_dev = int(0.25 * len(src_ids))
        role_of_src = {}
        for idx, sid in enumerate(src_ids):
            role_of_src[sid] = "fit" if idx < n_fit else ("dev" if idx < n_fit + n_dev else "test")

        cand_roles = {
            "fit": {"real": [f"real/{sid}" for sid in sorted(src_ids[:n_fit]) if sid in ff_fit_reals_set], "fake": []},
            "dev": {"real": list(ff_dev_reals), "fake": []},
            "test": {"real": list(ff_test_reals), "fake": []},
        }
        todo = []
        for sid, ulist in sorted(by_src.items()):
            role = role_of_src[sid]
            for uname, flist in ulist:
                if len(flist) > per_unit:
                    pick_idx = np.linspace(0, len(flist) - 1, per_unit).round().astype(int)
                    flist = [flist[k] for k in sorted(set(pick_idx))]
                safe_u = uname.replace("#", "_")
                out_dir = os.path.join(OUT, "DF40", cand, safe_u)
                cand_roles[role]["fake"].append(f"{cand}/{safe_u}")
                todo.append((out_dir, flist))

        splits_manifest["candidates"][cand] = cand_roles
        print(f"[DF40-{cand}] {len(todo)} units "
              f"(fit={len(cand_roles['fit']['fake'])}, dev={len(cand_roles['dev']['fake'])}, test={len(cand_roles['test']['fake'])})",
              flush=True)

        def handle_df40(model, item, z):
            out_dir, znames = item
            if is_done_dir(out_dir):
                return "skip"
            tmp_dir = out_dir + ".tmp"
            shutil.rmtree(tmp_dir, ignore_errors=True)
            os.makedirs(tmp_dir, exist_ok=True)
            n_ok = 0
            for zn in znames:
                buf = np.frombuffer(z.read(zn), np.uint8)
                img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
                face = align_bgr(model, img, pad_fallback=True)
                if face is not None:
                    cv2.imwrite(os.path.join(tmp_dir, os.path.basename(zn)), face)
                    n_ok += 1
            if n_ok == 0:
                shutil.rmtree(tmp_dir, ignore_errors=True)
                return "fail"
            os.replace(tmp_dir, out_dir)
            return "ok"

        run_parallel(todo, handle_df40, workers, f"DF40-{cand}", zip_path=zp)

    manifest_path = os.path.join(paths.REGISTRATION, "df40_splits_v1.json")
    json.dump(splits_manifest, open(manifest_path, "w"), indent=1)
    print(f"[DF40] wrote {manifest_path}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--datasets", default="dfdcp,cdf,dfd,ff,df40", help="Comma-separated subset of dfdcp,cdf,dfd,ff,df40")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--ff-fit-all", action="store_true", help="Also preprocess all 2,880 FF fit fake videos (for full 2nd base retrain)")
    ap.add_argument("--no-largest", action="store_true", help="Skip FF_largest and DFD_largest generation")
    ap.add_argument("--df40-frames", type=int, default=16)
    args = ap.parse_args()

    reg = load_reg()
    chosen = [x.strip().lower() for x in args.datasets.split(",") if x.strip()]
    t_all = time.time()
    for ds in chosen:
        if ds == "dfdcp":
            prep_dfdcp(reg, args.workers)
        elif ds == "cdf":
            prep_cdf(reg, args.workers)
        elif ds == "dfd":
            prep_dfd(reg, args.workers, do_largest=not args.no_largest)
        elif ds == "ff":
            prep_ff(reg, args.workers, ff_fit_all=args.ff_fit_all, do_largest=not args.no_largest)
        elif ds == "df40":
            prep_df40(reg, args.workers, per_unit=args.df40_frames)
        else:
            raise ValueError(f"Unknown dataset: {ds}")
    print(f"ALL_SELECTIVE_PREPROCESS_DONE in {(time.time() - t_all)/60.0:.1f} min", flush=True)


if __name__ == "__main__":
    main()
