"""CPU unit tests for the GPL re-implementation in experiments/stream.py (no dataset or GPU needed).

Loads the exact WatermarkGenerator, poincare, hyp_dist, and gpl_nce definitions directly from
experiments/stream.py's AST and verifies:
  1. Exact trainable parameter count (156,659 on 224x224 RGB input).
  2. Zero-initialized watermark returns the input tensor identically.
  3. Exponential map lands strictly inside the open Poincare ball (||h|| < 1).
  4. Hyperbolic InfoNCE loss is lower when features are closer to same-class centers and produces
     finite nonzero gradients on both features and watermark parameters.
  5. Conditional gradient projection removes the conflicting component (g_proj . g_base ~= 0) when
     g_task . g_base < 0 and leaves g_task unchanged when g_task . g_base >= 0.
"""

import ast
import math
from pathlib import Path

import torch
import torch.nn.functional as F

STREAM_PATH = Path(__file__).resolve().parent / "stream.py"
TARGET_NAMES = {"WatermarkGenerator", "poincare", "hyp_dist", "gpl_nce"}


def load_gpl_symbols():
    tree = ast.parse(STREAM_PATH.read_text())
    selected = [node for node in tree.body if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in TARGET_NAMES]
    assert {n.name for n in selected} == TARGET_NAMES, f"Missing GPL definitions in {STREAM_PATH}"
    mod = ast.Module(body=selected, type_ignores=[])
    ns = {"torch": torch, "F": F, "math": math}
    exec(compile(mod, str(STREAM_PATH), "exec"), ns)
    return ns


def project_grad(gt: torch.Tensor, gb: torch.Tensor, lam_g: float = 1.0) -> torch.Tensor:
    dot = float(gt @ gb)
    nb = float(gb @ gb)
    if dot < 0 and nb > 1e-20:
        return gt - lam_g * dot / nb * gb
    return gt.clone()


def main():
    torch.manual_seed(0)
    ns = load_gpl_symbols()
    WatermarkGenerator = ns["WatermarkGenerator"]
    poincare = ns["poincare"]
    hyp_dist = ns["hyp_dist"]
    gpl_nce = ns["gpl_nce"]

    # 1. Parameter count & 2. Zero-init identity
    wm = WatermarkGenerator((224, 224), lam_w=1.0)
    n_params = sum(p.numel() for p in wm.parameters())
    assert n_params == 156_659, f"Expected 156,659 parameters, got {n_params}"
    x = torch.randn(4, 3, 224, 224)
    xw = wm(x)
    assert torch.equal(xw, x), "Zero-initialized watermark must reproduce input exactly"

    # 3. Poincare ball radius & distance symmetry/positivity
    z = F.normalize(torch.randn(16, 64), dim=1)
    h = poincare(z, c=1.0)
    norms = h.norm(dim=-1)
    assert (norms < 1.0).all() and torch.allclose(norms, torch.full_like(norms, math.tanh(1.0)), atol=1e-5)
    dmat = hyp_dist(h, h)
    assert torch.isfinite(dmat).all() and (dmat >= 0).all()

    # 4. Hyperbolic InfoNCE monotonicity and gradient flow
    c0 = F.normalize(torch.randn(25, 64) + 2.0, dim=1)
    c1 = F.normalize(torch.randn(25, 64) - 2.0, dim=1)
    centers = {0: c0, 1: c1}
    y = torch.tensor([0, 0, 1, 1])
    z_near = torch.stack([c0[0], c0[1], c1[0], c1[1]]).detach().requires_grad_(True)
    z_far = torch.stack([c1[0], c1[1], c0[0], c0[1]]).detach().requires_grad_(True)
    loss_near = gpl_nce(z_near, y, centers, tau=0.1)
    loss_far = gpl_nce(z_far, y, centers, tau=0.1)
    assert loss_near.item() < loss_far.item(), f"Expected nearer loss < farther loss ({loss_near} vs {loss_far})"
    loss_far.backward()
    assert torch.isfinite(z_far.grad).all() and z_far.grad.norm().item() > 0

    # End-to-end watermark gradient check (with frozen linear backbone)
    proj = torch.nn.Linear(3 * 224 * 224, 64, bias=False)
    for p in proj.parameters():
        p.requires_grad = False
    z_wm = F.normalize(proj(wm(x).flatten(1)), dim=1)
    l_wm = gpl_nce(z_wm, y, centers, tau=0.1)
    l_wm.backward()
    assert wm.theta_w.grad is not None and torch.isfinite(wm.theta_w.grad).all() and wm.theta_w.grad.norm().item() > 0
    assert proj.weight.grad is None, "Frozen backbone must receive no gradients"

    # 5. Gradient projection (conflicting vs aligned)
    gb = torch.tensor([1.0, 2.0, -1.0, 0.5])
    gt_conflict = torch.tensor([-2.0, -1.0, 0.5, -0.5])
    assert float(gt_conflict @ gb) < 0
    gp_conflict = project_grad(gt_conflict, gb, lam_g=1.0)
    assert abs(float(gp_conflict @ gb)) < 1e-6, f"Conflicting component not removed: dot={float(gp_conflict @ gb)}"

    gt_aligned = torch.tensor([1.5, 1.0, -0.5, 0.2])
    assert float(gt_aligned @ gb) > 0
    gp_aligned = project_grad(gt_aligned, gb, lam_g=1.0)
    assert torch.equal(gp_aligned, gt_aligned), "Aligned gradient should not be modified"

    print(f"GPL CPU unit tests PASSED (n_params={n_params:,}, loss_near={loss_near.item():.4f} < loss_far={loss_far.item():.4f}).")


if __name__ == "__main__":
    main()
