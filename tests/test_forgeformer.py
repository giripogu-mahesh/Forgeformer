import torch
from forgeformer import ForgeFormer
from forgeformer.validation import architecture_test, exhaustive_test


def test_examples():
    model = ForgeFormer()
    a = torch.tensor([25, 99, 10, 58], dtype=torch.long)
    b = torch.tensor([37, 99, 89, 41], dtype=torch.long)
    with torch.inference_mode():
        assert torch.equal(model(a, b), a + b)


def test_all_pairs():
    model = ForgeFormer()
    correct, total = exhaustive_test(model)
    assert correct == total == 8100


def test_no_trainable_parameters():
    model = ForgeFormer()
    architecture_test(model)
    assert len(list(model.parameters())) == 0


def test_attention_is_single_source():
    model = ForgeFormer()
    a = torch.tensor([25])
    b = torch.tensor([37])
    with torch.inference_mode():
        _, trace = model(a, b, return_trace=True)
    for weight in trace["layer1_attention_weights"] + trace["layer2_attention_weights"]:
        assert torch.equal(weight, torch.ones_like(weight))


def test_invalid_inputs_rejected():
    model = ForgeFormer()
    try:
        model(torch.tensor([9]), torch.tensor([10]))
    except ValueError:
        pass
    else:
        raise AssertionError("Expected out-of-range operand to raise ValueError")
