# ForgeFormer — Mechanistic Interpretability Arithmetic Model

A manually wired, fixed-weight, two-layer Transformer-style arithmetic circuit that adds every pair of two-digit integers from 10 through 99.

## What it does

- Encodes two two-digit operands into a seven-position sequence.
- Uses explicit fixed Q/K/V/output projections in sparse attention routing heads.
- Routes the two units digits to a units computation slot.
- Computes the units digit and carry with a manually constructed MLP.
- Routes the two tens digits and units carry to a tens computation slot.
- Computes the tens digit and hundreds carry with a second manually constructed MLP.
- Decodes the three result digits into an integer.
- Exposes intermediate states, attention weights, hidden activations, and weights for inspection.
- Supports causal ablations of carry routing and active arithmetic neurons.

## Important architecture note

This is a **fixed sparse-routing Transformer-style circuit**, not a trained GPT-style Transformer. Every attention head has exactly one permitted source position, so its softmax attention weight is exactly 1. Q/K/V and output projections are explicit, fixed matrices; Q/K are zero because routing is prescribed by the mask, while V/output projections copy selected feature channels. The arithmetic MLP weights are explicitly constructed from the finite addition truth tables.

This project therefore demonstrates transparent information routing and manually specified arithmetic circuits. It does not demonstrate that a model learned addition or discovered an algorithm through training.

## Constraints

- No training loop.
- No optimizer.
- No gradient descent or backpropagation.
- No pretrained weights.
- No trainable parameters. All fixed matrices are registered as PyTorch buffers.

## Requirements

- Python 3.10+
- PyTorch 2.x

Install PyTorch using the instructions at https://pytorch.org/get-started/locally/ .

## Run

From this project directory:

```bash
python main.py
```

Choose operands:

```bash
python main.py --a 25 --b 37
```

Run all 8,100 input-pair tests:

```bash
python main.py --test
```

Run unit tests (install pytest first with `pip install pytest`):

```bash
pytest -q
```

## Interpretability tools

Inspect attention routes, active neurons, detector weights, biases, and intermediate activations:

```bash
python tools/inspect_model.py 25 37
```

Run ablation experiments:

```bash
python tools/run_ablations.py 25 37
```

Supported ablations:

- `units_carry`: zero the carry after the units MLP.
- `carry_route`: disable the attention head that carries the units carry to the tens slot.
- `active_units_neuron`: silence the active units-pair detector.
- `active_tens_neuron`: silence the active tens-pair-and-carry detector.

## Project layout

```text
forgeformer_project/
├── forgeformer/
│   ├── __init__.py
│   ├── config.py
│   ├── fixed.py
│   ├── arithmetic.py
│   ├── model.py
│   └── validation.py
├── tools/
│   ├── inspect_model.py
│   └── run_ablations.py
├── tests/
│   └── test_forgeformer.py
├── main.py
└── README.md
```

## Input domain

Both operands must be integers in the inclusive range 10–99. The model returns their exact sum, in the range 20–198.
