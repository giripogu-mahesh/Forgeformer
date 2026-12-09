"""Main entry point for ForgeFormer."""

import argparse
import torch
from forgeformer import ForgeFormer
from forgeformer.validation import run_all_tests


def main():
    parser = argparse.ArgumentParser(description="Run the fixed-weight ForgeFormer arithmetic model")
    parser.add_argument("--a", type=int, default=25, help="First two-digit operand")
    parser.add_argument("--b", type=int, default=37, help="Second two-digit operand")
    parser.add_argument("--test", action="store_true", help="Run the full 8,100-case test suite")
    args = parser.parse_args()

    model = ForgeFormer()
    print("ForgeFormer — fixed-weight mechanistic arithmetic model")
    print("No training, optimizer, backpropagation, or weight updates.\n")
    print("Parameter audit:", model.parameter_audit())

    a = torch.tensor([args.a], dtype=torch.long)
    b = torch.tensor([args.b], dtype=torch.long)
    with torch.inference_mode():
        answer, trace = model(a, b, return_trace=True)
    print(f"\nExample: {args.a} + {args.b} = {answer.item()}")
    print("Units result:", int(trace["units_output"][0, :10].argmax()),
          "carry:", int(trace["units_output"][0, 10]))
    print("Tens result:", int(trace["tens_output"][0, :10].argmax()),
          "hundreds carry:", int(trace["tens_output"][0, 10]))

    if args.test:
        print("\nRunning validation suite...")
        run_all_tests(model)


if __name__ == "__main__":
    main()
