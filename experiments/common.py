"""Shared pieces for the continual GenD experiments: model, task data, evaluation.

Reuses upstream GenD code unchanged (third_party/GenD @ 387a422): the HF model definition, the
uniformity/alignment losses and the training augmentations (applied to the PIL image before the
model's own preprocessing, as in src/dataset/base.py).
"""

import paths
import json
import os
import random
import sys

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset

GEND = paths.GEND_ROOT
sys.path.insert(0, GEND)
from src.config import Augmentations  # noqa: E402
from src.dataset.augmentations import init_augmentations  # noqa: E402
from src.hf.modeling_gend import GenD  # noqa: E402
from src.losses.unifalign import alignment, uniformity  # noqa: E402

REG = paths.REGISTRATION
W = paths.DATASETS
LN_KEYS = ("pre_layrnorm", "layer_norm1", "layer_norm2", "post_layernorm")
NUM_WORKERS = int(os.environ.get("GEND_NUM_WORKERS", "0" if sys.platform == "darwin" else "8"))


def get_device() -> torch.device:
    override = os.environ.get("GEND_DEVICE")
    if override:
        return torch.device(override)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


DEVICE = get_device()
AMP_DTYPE = (
    (torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16)
    if DEVICE.type == "cuda"
    else (torch.float16 if DEVICE.type == "mps" else torch.float32)
)


def autocast_ctx():
    if DEVICE.type == "cuda":
        return torch.autocast("cuda", dtype=AMP_DTYPE)
    if DEVICE.type == "mps":
        return torch.autocast("mps", dtype=torch.float16)
    return torch.autocast("cpu", enabled=False)


def empty_device_cache():
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()
    elif DEVICE.type == "mps" and hasattr(torch, "mps"):
        torch.mps.empty_cache()


# ----------------------------------------------------------------------------- data

def crop_dir(task: str, role: str, video: str, crop_mode: str = "mask") -> str:
    """Registration video id -> directory of GenD-preprocessed crops.
    crop_mode='mask' reproduces all submitted runs; crop_mode='largest' uses label-independent
    largest-face crops on FF++ and DFD (DFDC-P and CDF involve no masks)."""
    if task == "FF":
        if crop_mode == "largest" and not video.startswith("real/"):
            return f"{W}/FF_largest/{video}"
        return f"{W}/FF/{video}"
    if task == "FSh_probe":
        return f"{W}/FF/{video}"
    if task == "DFDCP":
        return f"{W}/DFDCP_{'test' if role == 'test' else 'train'}_aligned/{video}"
    if task == "DFD":
        if crop_mode == "largest" and not video.startswith("real/"):
            return f"{W}/DFD_largest/{video}"
        return f"{W}/DFD_masked/{video}"
    if task == "CDF":
        return f"{W}/CDFv2/{video}" if role == "test" else f"{W}/CDFv2_trainpool/{video}"
    if task.startswith("DF40_"):
        if video.startswith("real/"):
            return f"{W}/FF/{video}"
        return f"{W}/DF40/{video}"
    raise KeyError(task)


def load_registration():
    # v1.1 (approved amendment): CDF fit reals restricted to Celeb-real; set RADIAL_SPLITS=splits_v1 to reproduce v1 runs
    reg = json.load(open(f"{REG}/{os.environ.get('RADIAL_SPLITS', 'splits_v1.1')}.json"))
    sub = json.load(open(f"{REG}/eval_subsample_v1.json"))
    reg["tasks"]["CDF"]["dev"] = sub["CDF_dev"]
    # FSh probe reals = FF dev reals
    reg["tasks"]["FSh_probe"]["dev"]["real"] = reg["tasks"]["FF"]["dev"]["real"]
    # Revision R1: optionally load DF40 modern-generator task splits if present
    df40_path = f"{REG}/df40_splits_v1.json"
    if os.path.isfile(df40_path):
        df40 = json.load(open(df40_path))
        for cand, roles in df40.get("candidates", {}).items():
            reg["tasks"][f"DF40_{cand}"] = roles
    return reg


def videos(reg, task, role, label=None, crop_mode: str = "mask"):
    """[(video_dir, label)] for videos that have at least one crop; label 0 real / 1 fake."""
    out = []
    for lab, name in [(0, "real"), (1, "fake")]:
        if label is not None and lab != label:
            continue
        for v in reg["tasks"][task][role][name]:
            t = "FF" if (task == "FSh_probe" and lab == 0) else task
            d = crop_dir(t, role, v, crop_mode=crop_mode)
            if os.path.isdir(d) and os.listdir(d):
                out.append((d, lab))
    return out


def few_shot(reg, task, seed, n_real=25, n_fake=25, crop_mode: str = "mask"):
    rng = random.Random(f"{task}-{seed}")
    real = sorted(videos(reg, task, "fit", 0, crop_mode=crop_mode))
    fake = sorted(videos(reg, task, "fit", 1, crop_mode=crop_mode))
    return rng.sample(real, min(n_real, len(real))) + rng.sample(fake, min(n_fake, len(fake)))


def _source_key(task: str, video_dir: str, lab: int) -> str:
    """Best-effort source-video or target-identity key for paired real/fake few-shot sampling."""
    name = os.path.basename(video_dir.rstrip("/"))
    if task == "FF":
        return name if lab == 0 else name.split("_")[0]
    if task == "DFD":
        # real: <A>__<scene>, fake: <A>_<B>__<scene>__<hash> -> pair by (actor A, scene)
        parts = name.split("__")
        actor = parts[0] if lab == 0 else parts[0].split("_")[0]
        scene = parts[1] if len(parts) > 1 else ""
        return f"{actor}__{scene}"
    if task == "DFDCP":
        # real: <T>_<cam>_<n>, fake: <S>_<T>_<cam>_<n> -> pair by target video <T>_<cam>_<n>
        parts = name.split("_")
        return name if lab == 0 else "_".join(parts[1:])
    if task == "CDF":
        # real: idA_NNNN, fake: idA_idB_NNNN -> pair by source video (idA, NNNN)
        parts = name.split("_")
        return f"{parts[0]}_{parts[-1]}" if len(parts) >= 2 else name
    if task.startswith("DF40_"):
        return name if lab == 0 else name.split("_")[0]
    return name


def paired_few_shot(reg, task, seed, n_real=25, n_fake=25, crop_mode: str = "mask"):
    """Draw real/fake videos sharing the same source video where available; falls back to unpaired draws
    only if fewer than min(n_real, n_fake) matched pairs exist. Returns (video_list, pairing_stats)."""
    rng = random.Random(f"{task}-{seed}-paired")
    reals = sorted(videos(reg, task, "fit", 0, crop_mode=crop_mode))
    fakes = sorted(videos(reg, task, "fit", 1, crop_mode=crop_mode))
    fakes_by_key = {}
    for item in fakes:
        fakes_by_key.setdefault(_source_key(task, item[0], 1), []).append(item)
    matched = [(r, fakes_by_key[_source_key(task, r[0], 0)]) for r in reals if _source_key(task, r[0], 0) in fakes_by_key]
    rng.shuffle(matched)
    n_pairs = min(n_real, n_fake, len(matched))
    picked_r, picked_f = [], []
    used_r, used_f = set(), set()
    for r, flist in matched[:n_pairs]:
        f = rng.choice(flist)
        picked_r.append(r); used_r.add(r[0])
        picked_f.append(f); used_f.add(f[0])
    rem_r = [r for r in reals if r[0] not in used_r]
    rem_f = [f for f in fakes if f[0] not in used_f]
    extra_r = rng.sample(rem_r, min(n_real - len(picked_r), len(rem_r)))
    extra_f = rng.sample(rem_f, min(n_fake - len(picked_f), len(rem_f)))
    stats = {"task": task, "n_paired": n_pairs, "n_unpaired_real": len(extra_r), "n_unpaired_fake": len(extra_f),
             "available_pairs": len(matched)}
    return picked_r + extra_r + picked_f + extra_f, stats


def frames(video_list, per_video=None):
    """Expand videos to (frame_path, label, video_index); per_video=k keeps k evenly spaced frames."""
    out = []
    for vi, (d, lab) in enumerate(video_list):
        fs = sorted(os.listdir(d))
        if per_video and len(fs) > per_video:
            fs = [fs[i] for i in np.linspace(0, len(fs) - 1, per_video).round().astype(int)]
        out += [(f"{d}/{f}", lab, vi) for f in fs]
    return out


class FrameSet(Dataset):
    def __init__(self, items, preprocess, train: bool):
        self.items, self.preprocess = items, preprocess
        self.aug = init_augmentations(Augmentations()) if train else None

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, lab, vi = self.items[i]
        img = Image.open(path).convert("RGB")
        if self.aug is not None:
            img = self.aug(img)
        return self.preprocess(img), lab, vi


# ----------------------------------------------------------------------------- model

def load_model(src="yermandy/GenD_CLIP_L_14"):
    """HF repo id (released GenD), Lightning .ckpt from our GenD retrain, or trainable-only .pt state
    (e.g. demo/weights/gend_base_trainable.pt), loaded into the released model structure."""
    if src.endswith(".ckpt"):
        model = GenD.from_pretrained("yermandy/GenD_CLIP_L_14")
        sd = torch.load(src, map_location="cpu", weights_only=False)["state_dict"]
        model.load_state_dict(sd, strict=True)
    elif src.endswith(".pt"):
        model = GenD.from_pretrained("yermandy/GenD_CLIP_L_14")
        sd = torch.load(src, map_location="cpu", weights_only=True)
        model.load_state_dict(sd, strict=False)
    else:
        model = GenD.from_pretrained(src)
    model = model.to(DEVICE)
    # GenD's own rule (src/model/GenD.py: substring match of unfreeze_layers): CLIP uses LN_KEYS; the PE and DINO
    # configs (src/exp/wacv_rebuttal.py) list ["norm_pre", "norm1", "norm2", "norm"], i.e. every name containing "norm"
    keys = LN_KEYS if "clip" in model.config.backbone.lower() else ("norm_pre", "norm1", "norm2", "norm")
    for n, p in model.named_parameters():
        p.requires_grad = any(k in n for k in keys) or n.startswith("model.")
    return model


def trainable_state(model):
    return {n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}


def load_trainable_state(model, state):
    missing = set(trainable_state(model)) ^ set(state)
    assert not missing, missing
    model.load_state_dict(state, strict=False)


def embed(model, x):
    """Returns (logits, unit-norm features). The LinearNorm head normalises its input itself."""
    f = model.feature_extractor(x)
    return model.model(f), F.normalize(f.float(), dim=1)


def gend_loss(logits, z, y, ce=1.0, unif=0.5, align=0.1):
    return ce * F.cross_entropy(logits.float(), y) + unif * uniformity(z) + align * alignment(z, y)


# ----------------------------------------------------------------------------- evaluation

@torch.no_grad()
def score(model, video_list, per_video=8, batch=128, return_preds=False):
    model.eval()
    items = frames(video_list, per_video)
    dl = DataLoader(FrameSet(items, model.feature_extractor.preprocess, False), batch_size=batch, num_workers=NUM_WORKERS)
    p = np.zeros(len(items))
    vid = np.array([v for _, _, v in items])
    k = 0
    for x, _, _ in dl:
        with autocast_ctx():
            logits, _ = embed(model, x.to(DEVICE, non_blocking=(DEVICE.type == "cuda")))
        p[k:k + len(x)] = logits.float().softmax(-1)[:, 1].cpu().numpy()
        k += len(x)
    vp = np.array([p[vid == i].mean() for i in range(len(video_list))])
    y = np.array([lab for _, lab in video_list])
    if return_preds:
        return _summary(y, vp), {"video": [d for d, _ in video_list], "label": y.tolist(), "p_fake": vp.tolist()}
    return _summary(y, vp)


def _summary(y, vp):
    auc = float(roc_auc_score(y, vp)) if len(np.unique(y)) > 1 else float("nan")
    return {
        "auroc": auc,
        "acc@0.5": float(((vp > 0.5) == y).mean()),
        "real_fpr@0.5": float((vp[y == 0] > 0.5).mean()) if (y == 0).any() else float("nan"),
        "fake_tpr@0.5": float((vp[y == 1] > 0.5).mean()) if (y == 1).any() else float("nan"),
        "n_real": int((y == 0).sum()),
        "n_fake": int((y == 1).sum()),
    }


# ----------------------------------------------------------------------------- sealed unseen panel (C1 only)

def panel_sets():
    """registration/unseen_panel_v1.md + amendment P1. Returns {name: [(dir, label)]}."""
    def units(root, real_src, fake_srcs):
        out = [(f"{root}/{real_src}/{u}", 0) for u in sorted(os.listdir(f"{root}/{real_src}"))]
        for fs in fake_srcs:
            out += [(f"{root}/{fs}/{u}", 1) for u in sorted(os.listdir(f"{root}/{fs}"))]
        return out
    sets = {
        "WDF_aligned": units(f"{W}/WildDeepfake_test_aligned", "real", ["fake"]),
        "WDF_provided": units(f"{W}/WildDeepfake_test_provided", "real", ["fake"]),
    }
    for g in ["inpainting", "insight", "text2img"]:
        sets[f"DFF_{g}"] = units(f"{W}/DeepFakeFace_aligned", "real", [g])
    return sets


def score_panel(model):
    res, preds = {}, {}
    ps = panel_sets()
    wdf_keys = ["WDF_aligned"] if os.environ.get("GEND_SKIP_WDF_PROVIDED") == "1" else ["WDF_aligned", "WDF_provided"]
    for name in wdf_keys:
        res[name], preds[name] = score(model, ps[name], per_video=None, return_preds=True)
    # Score DeepFakeFace shared genuine images ONCE (bit-identical to scoring 3x, saves 2,000 images/run)
    dff_root = f"{W}/DeepFakeFace_aligned"
    real_vl = [(f"{dff_root}/real/{u}", 0) for u in sorted(os.listdir(f"{dff_root}/real"))]
    _, real_pred = score(model, real_vl, per_video=None, return_preds=True)
    for g in ["inpainting", "insight", "text2img"]:
        fake_vl = [(f"{dff_root}/{g}/{u}", 1) for u in sorted(os.listdir(f"{dff_root}/{g}"))]
        _, fake_pred = score(model, fake_vl, per_video=None, return_preds=True)
        vids = real_pred["video"] + fake_pred["video"]
        ys = np.array(real_pred["label"] + fake_pred["label"])
        ps_arr = np.array(real_pred["p_fake"] + fake_pred["p_fake"])
        res[f"DFF_{g}"] = _summary(ys, ps_arr)
        preds[f"DFF_{g}"] = {"video": vids, "label": ys.tolist(), "p_fake": ps_arr.tolist()}
    dff = float(np.mean([res[f"DFF_{g}"]["auroc"] for g in ["inpainting", "insight", "text2img"]]))
    res["U"] = {"auroc": float(np.mean([res["WDF_aligned"]["auroc"], dff])), "DFF_mean": dff}
    return res, preds
