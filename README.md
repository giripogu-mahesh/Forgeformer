# ForgeFormer | Inside a two-layer arithmetic Transformer

How does a carry move from the units column to the tens column? ForgeFormer makes that path explicit with fixed attention masks and two hand-wired PyTorch MLPs. Both inputs are integers from 10 to 99.

## Follow one calculation

For **25 + 37**, the first MLP receives 5 and 7. It produces the units digit 2 and a carry of 1. A separate attention head routes that carry to the tens computation, where 2 + 3 + 1 gives 6. The decoded sum is **62**.

```mermaid
flowchart TD
  A["25 + 37"] --> B["Units digits 5 and 7"]
  A --> C["Tens digits 2 and 3"]
  B --> D["Units MLP"]
  D --> E["Units digit 2"]
  D --> F["Carry head passes 1"]
  C --> G["Tens MLP"]
  F --> G
  G --> H["Tens digit 6"]
  H --> I["Decode 62"]
  E --> I
```

## Test the role of the carry head

After [setup](#requirements), run the same intervention on two inputs. Only the second units digit changes.

```bash
python tools/run_ablations.py 25 37
python tools/run_ablations.py 25 31
```

| Input | Expected baseline | Expected with `carry_route` disabled | Why |
| --- | ---: | ---: | --- |
| 25 + 37 | 62 | 52 | Losing the carry removes one ten. |
| 25 + 31 | 56 | 56 | No carry is needed. |

These are predictions from the circuit design. Compare them with the script output. The second example controls for whether blocking the head changes a sum that needs no carry.

[Model implementation](forgeformer/model.py) · [Ablation script](tools/run_ablations.py) · [Correctness tests](tests/test_forgeformer.py)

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
python -m pytest -q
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
