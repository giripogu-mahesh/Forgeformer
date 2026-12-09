"""Run simple causal ablations to test the role of key components."""

import argparse
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from forgeformer import ForgeFormer


def main(a_value: int, b_value: int):
    model = ForgeFormer()
    a = torch.tensor([a_value], dtype=torch.long)
    b = torch.tensor([b_value], dtype=torch.long)
    expected = a_value + b_value

    experiments = [
        (None, "baseline"),
        ("units_carry", "zero the units carry before layer 2"),
        ("carry_route", "disable the attention head that routes carry"),
        ("active_units_neuron", "silence the active units pair detector"),
        ("active_tens_neuron", "silence the active tens/carry detector"),
    ]

    print(f"Ablation study for {a_value} + {b_value} (expected {expected})")
    with torch.inference_mode():
        for ablation, description in experiments:
            prediction, trace = model(a, b, return_trace=True, ablation=ablation)
            print(f"\n{description}")
            print("  ablation:", ablation)
            print("  prediction:", prediction.item())
            print("  correct:", prediction.item() == expected)
            print("  units carry:", trace["units_output"][0, 10].item())
            print("  tens input carry channel:", trace["tens_input"][0, 20].item())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("a", type=int, nargs="?", default=25)
    parser.add_argument("b", type=int, nargs="?", default=37)
    args = parser.parse_args()
    main(args.a, args.b)
