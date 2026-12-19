"""Measure the binary GenD head displacement along an ordered checkpoint trajectory."""

import argparse
from pathlib import Path

import torch


def score_head(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if "state_dict" in state:
        state = state["state_dict"]
    weight = state["model.linear.weight"].double()
    bias = state["model.linear.bias"].double()
    if weight.ndim != 2 or weight.shape[0] != 2 or bias.shape != (2,):
        raise ValueError(f"{path} must contain a two-class linear GenD head")
    return weight[1] - weight[0], bias[1] - bias[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path, help="Initial GenD trainable state")
    parser.add_argument("stages", type=Path, nargs="+", help="States of one method in chronological order")
    args = parser.parse_args()

    previous = args.base
    weight, bias = score_head(previous)
    print("previous\tcurrent\tprevious_w_norm\tdelta_w_norm\tabs_delta_c")
    for path in args.stages:
        next_weight, next_bias = score_head(path)
        if next_weight.shape != weight.shape:
            raise ValueError(f"Head dimensions differ between {previous} and {path}")
        delta = torch.linalg.vector_norm(next_weight - weight).item()
        offset = (next_bias - bias).abs().item()
        print(f"{previous}\t{path}\t{weight.norm().item():.6f}\t{delta:.6f}\t{offset:.6f}")
        previous, weight, bias = path, next_weight, next_bias


if __name__ == "__main__":
    main()
