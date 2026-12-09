"""Correctness and architectural validation utilities."""

import torch
from .config import MIN_OPERAND, MAX_OPERAND
from .model import ForgeFormer


def exhaustive_test(model: ForgeFormer, batch_size: int = 1024) -> tuple[int, int]:
    values = torch.arange(MIN_OPERAND, MAX_OPERAND + 1, dtype=torch.long)
    aa, bb = torch.meshgrid(values, values, indexing="ij")
    a, b = aa.reshape(-1), bb.reshape(-1)
    correct = 0
    failures = []
    with torch.inference_mode():
        for start in range(0, a.numel(), batch_size):
            end = min(start + batch_size, a.numel())
            pred = model(a[start:end], b[start:end])
            expected = a[start:end] + b[start:end]
            mask = pred == expected
            correct += int(mask.sum())
            if not bool(mask.all()) and len(failures) < 10:
                bad = (~mask).nonzero(as_tuple=False).flatten()
                for local_idx in bad[:10 - len(failures)]:
                    i = start + int(local_idx)
                    failures.append((int(a[i]), int(b[i]), int(pred[local_idx]), int(a[i] + b[i])))
    total = a.numel()
    print(f"Exhaustive addition test: {correct}/{total} correct")
    if failures:
        print("First failures (a, b, predicted, expected):")
        for item in failures:
            print("  ", item)
        raise AssertionError(f"{total - correct} addition cases failed")
    print("PASS: all two-digit operand pairs are correct.")
    return correct, total


def architecture_test(model: ForgeFormer) -> None:
    audit = model.parameter_audit()
    assert audit["trainable_parameter_count"] == 0, audit
    assert audit["parameter_count"] == 0, audit
    assert audit["fixed_buffer_count"] > 0, audit
    print("Architecture audit:", audit)

    a = torch.tensor([25, 99, 10, 58])
    b = torch.tensor([37, 99, 89, 41])
    with torch.inference_mode():
        first = model(a, b)
        second = model(a, b)
    assert torch.equal(first, second), "Model is not deterministic"
    assert torch.equal(first, a + b), "Example batch failed"
    print("PASS: deterministic outputs and fixed-weight audit.")


def run_all_tests(model: ForgeFormer) -> None:
    architecture_test(model)
    exhaustive_test(model)
