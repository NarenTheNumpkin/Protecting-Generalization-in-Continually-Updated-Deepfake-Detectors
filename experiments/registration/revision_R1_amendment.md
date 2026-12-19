# Amendment R1-A: Revision R1 Implementation Notes

- **Date:** 2026-12-03
- **Parent registration:** `revision_R1.md` (SHA-256 `02d37164d12849ae0293191bd76640084e6588b986e5ddf9bb341c0fe902e3be`)
- **Scope:** Three bugfix/engineering updates applied prior to executing the locked Revision R1 test queues; none alters any pre-registered hypothesis, dataset split, evaluation protocol, or standard S1/S2/S3/PE/Long-9 mathematical behavior.

1. **Class-frame-density balancing for asymmetric video frame counts (`experiments/stream.py::train_task`):**
   - `FF++` genuine videos contain 32 extracted frames per video whereas `DF40` forgery units contain 8 extracted frames per unit. Without balancing, the `25 + 25` few-shot training pool had 800 genuine frames vs. 200 fake frames (4:1 class imbalance).
   - Updated `train_task` to cap `per_video = round(min(median_real, median_fake))` **only** when `max(median_real, median_fake) / min(median_real, median_fake) > 1.5`.
   - Zero effect on `FF`, `DFDCP`, `DFD`, and `CDF` (where both classes have median ~32 frames/video); balances `DF40_sadtalker` to exact `200 real + 200 fake` frames (`25 + 25` videos $\times$ 8 frames).
   - Verified on `dev` (`FF -> DF40_sadtalker`) prior to running test queues; discarded the single pre-fix imbalanced run (`r1_p1_standalone_DF40_sadtalker/seq_seed0`).

2. **Bit-identical evaluation optimizations (`experiments/common.py`, `experiments/stream.py`):**
   - `AMP_DTYPE` automatically selects `torch.float16` on GPUs with compute capability `< 8.0` (T4) and `torch.bfloat16` on compute capability `>= 8.0` (L4/A100).
   - `score_panel()` evaluates the shared `DeepFakeFace_aligned/real` folder once instead of three redundant times (bit-identical AUROCs for `DFF_inpainting`, `DFF_insight`, `DFF_text2img`, and `U`).
   - Added opt-in `GEND_SKIP_WDF_PROVIDED=1` to skip the secondary `WDF_provided` diagnostic during large revision sweeps (`U` uses `WDF_aligned` + `DFF` only, so `U` is bit-identical).
   - Added `RUNS_DIR/_base_cache/` to reuse identical base-stage (`after: stream[0]`) evaluations across runs sharing `(init, eval_role, crop_mode, target_tasks)`.

3. **Signed denominator fix for logged `ewc_ratio` (`experiments/stream.py`, `experiments/run_colab_queue.py`):**
   - Because GenD's uniformity term makes `terms["gend"]` negative (~`-1.25`), the original `max(terms["gend"], 1e-8)` denominator clamped to `1e-8`.
   - Fixed to `weighted_pen / max(abs(terms["gend"]), 1e-8)`, and updated `phase_p2_test` to log `dev_gain` and mean `ewc_ratio` across all EWC dev candidates while enforcing `ewc_ratio >= 0.01` when selecting the matched-plasticity EWC configuration closest to $G^* = 1.0273$.
