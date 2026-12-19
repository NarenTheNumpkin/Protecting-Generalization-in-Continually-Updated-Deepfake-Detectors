# Pre-Registration: Revision R1 (IEEE Access Major Revision Runs)

- **Date:** 2026-12-03
- **Parent registrations:** `confirmation_C1.md`, `journal_J1.md`, `journal_J2.md`, `journal_J3.md`, `journal_J4.md`, `splits_v1.1.json`, `eval_subsample_v1.json`, `df40_splits_v1.json`.
- **Base checkpoint:** Clean FF++-selected CLIP ViT-L/14 retrain (`demo/weights/gend_base_trainable.pt`, identical trainable weights to `best_mAP.ckpt` epoch 8; unseen-panel reproduction verified on freshly aligned crops: `DFF_inpainting=88.88%`, `DFF_insight=88.10%`, `DFF_text2img=78.02%`, `CDF_test=91.95%`).
- **Status note:** All test-set experiments below (Blocks R1-P1 through R1-P5) are locked **before** running any revision training or sealed test evaluation. Block R1-P6 (ArcFace Celeb-DF vs. DeepFakeFace identity-overlap audit) was an inference-only audit of static face identities and has already been archived in `results/cdf_dff_overlap_audit.json` (`0/996` overlap with `CDF fit` identities `id59–id61`; `3/996` with `CDF dev/test` only).

---

## Block R1-P1: Hard Modern-Generator Update Task (Reviewer 1, Point 1)

- **Candidate pool (`df40_splits_v1.json`):** Four modern DF40 forgery families — `DF40_pixart` (PixArt-$\alpha$ diffusion transformer), `DF40_SiT` (Scalable Interpolant Transformer), `DF40_sadtalker` (audio-driven talking-head video), and `DF40_wav2lip` (lip-sync talking-head video). Fake units are partitioned strictly identity-disjoint across `fit` (50%), `dev` (25%), and `test` (25%); `dev` and `test` genuine videos are the unseen `FF` `dev` (140) and `FF` `test` (140) reals (never seen in FF++ base training).
- **Pre-registered eligibility rule:** Screen all four candidates on `dev` with the clean base checkpoint (`experiments/df40_screen.py`). Report all four dev base AUROCs regardless of outcome. Any candidate with **base `dev` AUROC $\le 75.0\%$** is eligible; select the lowest-AUROC eligible candidate as the primary hard task $\mathcal{T}_{\mathrm{hard}}$ (and if both a talking-head and a diffusion candidate qualify, report both where budget permits; if none is $\le 75.0\%$, select the single hardest candidate and state this transparently).
- **Streams & seeds (seeds 0–4, 25+25 few-shot videos per task):**
  1. **Standalone hard update:** `FF -> HARD` (isolates whether genuine anchoring prevents learning an initially missed forgery).
  2. **Appended continual stream:** `FF -> DFDCP -> DFD -> CDF -> HARD` (tests hard-task acquisition after three face-swap updates).
- **Methods:** `seq` (Seq. FT), `lwf` ($\lambda_l = 2$, matched-plasticity setting from J4), `realkd` (GA alone, $\lambda_g = 3$), `realkd_lwf` (GA+LwF, $\lambda_g = \lambda_l = 1$), and `wise_ft` ($\alpha^*$ selected on `dev`).
- **Primary metrics:** Pre- vs. post-update AUROC and TPR@5%FPR on $\mathcal{T}_{\mathrm{hard}}$ test split, immediate gain $\Delta\mathcal{T}_{\mathrm{hard}}$, average forgetting AF on `FF/DFDCP/DFD/CDF`, and sealed unseen-panel $U$ (plus family breakdown).

## Block R1-P2: Tuned EWC, Matched-Gain GPL, and GPL Fidelity (Reviewer 1, Point 3)

- **Common plasticity target:** J4 development immediate-gain target $G^* = 1.0273$ on S1 (`FF -> DFDCP -> DFD -> CDF`, seed 0 `dev`).
- **EWC tuning:** Sweep `--ewc-mode` $\in \{\text{actual\_batch}, \text{per\_sample}\}$ and $\lambda_{\mathrm{EWC}} \in \{10, 10^2, 10^3, 10^4, 10^5\}$ on `dev` (seed 0). Verify active regularization via logged `ewc_ratio` $> 0.01$. Select the configuration closest to $G^* = 1.0273$ on `dev`, then evaluate on sealed `test` + unseen panel across **seeds 0–4**.
- **GPL matched-plasticity tuning:** Sweep `--gpl-lr` $\in \{2\cdot10^{-4}, 3\cdot10^{-4}, 5\cdot10^{-4}, 7\cdot10^{-4}\}$ on `dev` (seed 0) to match $G^* = 1.0273$ (resolving the unmatched 2.51 vs. 0.74 gain gap), then evaluate on sealed `test` + unseen panel across **seeds 0–4**.
- **Planned matched-gain tests (5-seed paired one-sided $t$-tests on $U$, Holm-corrected):**
  - `R1-EWC`: GA+LwF $>$ tuned EWC on $U$ at matched dev gain.
  - `R1-GPL`: GA+LwF $>$ matched-gain GPL on $U$ at matched dev gain.
- **GPL fidelity validation (optional/secondary if CUDA budget permits):** Run our GPL module on the Zhang et al. (ICCV 2025) Xception benchmark split and report AA/AF alongside the published reference (AA 92.14%, AF 1.42%).

## Block R1-P3: WiSE-FT Interpolation & GA ($\lambda_g = 3$) Replication (Reviewer 1, Point 4)

- **WiSE-FT (`experiments/wise_ft.py --stagewise`):** Interpolate trainable LayerNorm + head parameters between `gend_base_trainable.pt` and `Seq. FT` stage checkpoints across $\alpha \in \{0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0\}$ on `dev` (seed 0); select $\alpha^*$ closest to $G^* = 1.0273$; evaluate $\alpha^*$ on sealed `test` + unseen panel across **seeds 0–4** (plus full $\alpha$-curve Pareto frontier on seed 0).
- **Planned test (`R1-WISE`):** 5-seed paired comparison of GA+LwF vs. WiSE-FT ($\alpha^*$) on $U$ and AA.
- **GA alone ($\lambda_g = 3$) multi-setting replication:** Run `realkd --lam 3` alongside `realkd_lwf` on:
  - Task order `S2` (`FF,DFDCP,CDF,DFD`), seed 0
  - Task order `S3` (`FF,DFD,DFDCP,CDF`), seed 0
  - Perception Encoder (`yermandy/GenD_PE_L`) on `S1`, seed 0
  - Nine-update stream (`Long-9`), seed 0
  - 32-frame calibration (ECE/ACC@0.5) and 13-condition image degradation robustness ($U_{\mathrm{deg}}$), seed 0.

## Block R1-P4: Multi-Seed Mechanism Controls & Second Base Checkpoint (Reviewer 1, Point 5)

- **Mechanism controls across seeds:** Run `randkd` and `fakekd` (`--lam 1`) on `S1` for **seeds 1–4** (combining with archived/reproduced seed 0 for full 5-seed paired one-sided $t$-tests of M1 `GA > fakekd`, M2 `GA > randkd`, M3 `GA > Sym. KD` on $U$ with Holm correction).
- **Second independent base checkpoint (CUDA GPU, optional if Colab compute permits):** Retrain a second clean FF++-selected CLIP ViT-L/14 GenD base model (seed 1) and run core `S1` (`seq`, `lwf`, `realkd` $\lambda_g=3$, `realkd_lwf`) to verify base-checkpoint generality.

## Block R1-P5: Shortcut-Learning Controls (Reviewer 1, Point 6)

- **Source-paired few-shot sampling (`--paired`):** Run `S1` across **seeds 0–4** with `--paired` for `seq`, `lwf` ($\lambda_l=2$), `realkd` ($\lambda_g=3$), and `realkd_lwf` (recording exact per-task `pairing` stats in `results.json`).
- **End-to-end label-independent crops (`--crop-mode largest`):** Run `S1` training **and** evaluation across **seeds 0–4** with `--crop-mode largest` (using `DFD_largest` and `FF_largest`; zero ground-truth masks used at any stage) for `seq`, `lwf` ($\lambda_l=2$), `realkd` ($\lambda_g=3$), and `realkd_lwf`.
- **Planned tests (5-seed paired one-sided $t$-tests on $U$):** Verify `GA+LwF > LwF` and `GA+LwF > Seq. FT` under both `--paired` and `--crop-mode largest`.

## Block R1-P6: Celeb-DF vs. DeepFakeFace Identity-Overlap Audit (Reviewer 1, Point 2 — Completed)

- Executed via `experiments/audit_cdf_dff_overlap.py` (`buffalo_l/w600k_r50.onnx`, thresholds $\cos \in \{0.35, 0.45, 0.55\}$); archived in `results/cdf_dff_overlap_audit.json`.
