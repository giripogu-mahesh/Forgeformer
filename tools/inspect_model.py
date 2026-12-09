"""Print attention routes, active neurons, weights, and intermediate values."""

import argparse
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from forgeformer import ForgeFormer


def inspect(a_value: int, b_value: int):
    model = ForgeFormer()
    a = torch.tensor([a_value], dtype=torch.long)
    b = torch.tensor([b_value], dtype=torch.long)
    with torch.inference_mode():
        answer, trace = model(a, b, return_trace=True)

    print("\nFORGEFORMER TRACE")
    print(f"Input: {a_value} + {b_value}")
    print(f"Encoded sequence shape: {tuple(trace['input_embeddings'].shape)}")

    print("\nLayer 1 attention heads:")
    for index, head in enumerate(model.layer1_attention.heads):
        print(
            f"  head {index}: position {head.source_position} -> "
            f"position {head.destination_position}; "
            f"features [{head.source_start}:{head.source_end}] -> "
            f"[{head.destination_start}:{head.destination_end}]; "
            f"attention={trace['layer1_attention_weights'][index].item():.1f}"
        )

    units_active = torch.where(trace["units_hidden"][0] > 0)[0].tolist()
    print("\nUnits MLP:")
    print("  input:", trace["units_input"][0].tolist())
    print("  active detector indices:", units_active)
    for neuron in units_active:
        da, db = divmod(neuron, 10)
        print(f"  neuron {neuron} represents digit pair ({da}, {db})")
        print("  detector weights:", model.units_mlp.detector.weight[neuron].tolist())
        print("  detector bias:", model.units_mlp.detector.bias[neuron].item())
        print("  activation:", trace["units_hidden"][0, neuron].item())
    print("  output digit logits/features:", trace["units_output"][0, :10].tolist())
    print("  carry:", trace["units_output"][0, 10].item())

    print("\nLayer 2 attention heads:")
    for index, head in enumerate(model.layer2_attention.heads):
        print(
            f"  head {index}: position {head.source_position} -> "
            f"position {head.destination_position}; "
            f"features [{head.source_start}:{head.source_end}] -> "
            f"[{head.destination_start}:{head.destination_end}]; "
            f"attention={trace['layer2_attention_weights'][index].item():.1f}"
        )

    tens_active = torch.where(trace["tens_hidden"][0] > 0)[0].tolist()
    print("\nTens MLP:")
    print("  input:", trace["tens_input"][0].tolist())
    print("  active detector indices:", tens_active)
    for neuron in tens_active:
        pair, carry = divmod(neuron, 2)
        ta, tb = divmod(pair, 10)
        print(f"  neuron {neuron} represents ({ta}, {tb}, carry={carry})")
        print("  detector weights:", model.tens_mlp.detector.weight[neuron].tolist())
        print("  detector bias:", model.tens_mlp.detector.bias[neuron].item())
        print("  activation:", trace["tens_hidden"][0, neuron].item())
    print("  output digit features:", trace["tens_output"][0, :10].tolist())
    print("  hundreds carry:", trace["tens_output"][0, 10].item())
    print("\nFinal decoded answer:", answer.item())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("a", type=int, nargs="?", default=25)
    parser.add_argument("b", type=int, nargs="?", default=37)
    args = parser.parse_args()
    inspect(args.a, args.b)
