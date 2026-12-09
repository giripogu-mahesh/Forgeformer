"""Complete manually wired two-layer ForgeFormer arithmetic model."""

import torch
import torch.nn as nn

from .config import (
    MIN_OPERAND, MAX_OPERAND, SEQ_LEN, CONTENT_DIM, D_MODEL,
    POS_A_TENS, POS_A_UNITS, POS_B_TENS, POS_B_UNITS,
    POS_UNITS_SLOT, POS_TENS_SLOT, POSITION_FEATURE_START,
)
from .arithmetic import UnitsCarryMLP, TensCarryMLP
from .fixed import FixedMultiHeadAttention


class ForgeFormer(nn.Module):
    """A fixed-weight Transformer-style arithmetic circuit.

    The two attention layers use explicit Q/K/V/O projections and fixed
    one-source routing masks. The MLPs perform the finite-domain arithmetic.
    No parameter is trainable; fixed matrices are registered as buffers.
    """

    def __init__(self):
        super().__init__()
        self.units_mlp = UnitsCarryMLP()
        self.tens_mlp = TensCarryMLP()

        # Route four digit fields into two computation slots.
        self.layer1_attention = FixedMultiHeadAttention(D_MODEL, [
            (POS_A_UNITS, POS_UNITS_SLOT, 0, 10, 0, 10),
            (POS_B_UNITS, POS_UNITS_SLOT, 0, 10, 10, 20),
            (POS_A_TENS, POS_TENS_SLOT, 0, 10, 0, 10),
            (POS_B_TENS, POS_TENS_SLOT, 0, 10, 10, 20),
        ])

        # Re-read the tens digits and route the units carry to the tens slot.
        self.layer2_attention = FixedMultiHeadAttention(D_MODEL, [
            (POS_A_TENS, POS_TENS_SLOT, 0, 10, 0, 10),
            (POS_B_TENS, POS_TENS_SLOT, 0, 10, 10, 20),
            (POS_UNITS_SLOT, POS_TENS_SLOT, 10, 11, 20, 21),
        ])

    @staticmethod
    def encode_batch(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """Encode operand batches into [batch, 7 positions, 28 features]."""
        if a.ndim != 1 or b.ndim != 1 or a.shape != b.shape:
            raise ValueError("a and b must be one-dimensional tensors of equal shape")
        if a.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64) or b.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64):
            raise TypeError("Operands must be integer tensors")
        if torch.any((a < MIN_OPERAND) | (a > MAX_OPERAND)) or torch.any((b < MIN_OPERAND) | (b > MAX_OPERAND)):
            raise ValueError(f"Operands must be in [{MIN_OPERAND}, {MAX_OPERAND}]")

        batch = a.numel()
        x = torch.zeros(batch, SEQ_LEN, D_MODEL, dtype=torch.float32, device=a.device)
        rows = torch.arange(batch, device=a.device)
        x[rows, POS_A_TENS, a // 10] = 1.0
        x[rows, POS_A_UNITS, a % 10] = 1.0
        x[rows, POS_B_TENS, b // 10] = 1.0
        x[rows, POS_B_UNITS, b % 10] = 1.0

        # Explicit operator token feature at content channel 20, plus fixed
        # one-hot positional features at channels 21..27 for every position.
        x[:, 2, 20] = 1.0
        for position in range(SEQ_LEN):
            x[:, position, POSITION_FEATURE_START + position] = 1.0
        return x

    def forward(self, a: torch.Tensor, b: torch.Tensor, return_trace: bool = False,
                ablation: str | None = None):
        allowed_ablations = {
            None, "units_carry", "carry_route", "active_units_neuron", "active_tens_neuron"
        }
        if ablation not in allowed_ablations:
            raise ValueError(f"Unknown ablation {ablation!r}; choose from {allowed_ablations}")

        x = self.encode_batch(a, b)
        routed1, attn1 = self.layer1_attention(x)
        state1 = x + routed1

        units_input = state1[:, POS_UNITS_SLOT, 0:20]
        units_output, units_hidden = self.units_mlp(units_input)

        if ablation == "active_units_neuron":
            active = ((a % 10) * 10 + (b % 10)).long()
            units_hidden = units_hidden.clone()
            units_hidden[torch.arange(a.numel(), device=a.device), active] = 0.0
            units_output = self.units_mlp.readout(units_hidden)
        if ablation == "units_carry":
            units_output = units_output.clone()
            units_output[:, 10] = 0.0

        # Write units result (channels 0..9) and carry (channel 10) to U_SLOT.
        state1 = state1.clone()
        state1[:, POS_UNITS_SLOT, 0:CONTENT_DIM] = 0.0
        state1[:, POS_UNITS_SLOT, 0:11] = units_output

        disabled_layer2_heads = {2} if ablation == "carry_route" else set()
        routed2, attn2 = self.layer2_attention(state1, disabled_heads=disabled_layer2_heads)
        # Layer 1 already populated the tens slot. Layer 2 deliberately
        # refreshes its arithmetic content rather than adding duplicate
        # one-hot features through a residual connection. Positional channels
        # are preserved unchanged.
        state2 = state1.clone()
        state2[:, POS_TENS_SLOT, 0:CONTENT_DIM] = routed2[:, POS_TENS_SLOT, 0:CONTENT_DIM]
        tens_input = state2[:, POS_TENS_SLOT, 0:21]
        tens_output, tens_hidden = self.tens_mlp(tens_input)

        if ablation == "active_tens_neuron":
            tens_a = (a // 10).long()
            tens_b = (b // 10).long()
            carry = state2[:, POS_TENS_SLOT, 20].round().long()
            active = ((tens_a * 10 + tens_b) * 2 + carry).long()
            tens_hidden = tens_hidden.clone()
            tens_hidden[torch.arange(a.numel(), device=a.device), active] = 0.0
            tens_output = self.tens_mlp.readout(tens_hidden)

        units_digit = units_output[:, :10].argmax(dim=-1)
        tens_digit = tens_output[:, :10].argmax(dim=-1)
        hundreds_digit = tens_output[:, 10].round().long()
        prediction = 100 * hundreds_digit + 10 * tens_digit + units_digit

        if not return_trace:
            return prediction

        trace = {
            "input_embeddings": x,
            "layer1_attention_output": routed1,
            "layer1_attention_weights": attn1,
            "layer1_state": state1,
            "units_input": units_input,
            "units_hidden": units_hidden,
            "units_output": units_output,
            "layer2_attention_output": routed2,
            "layer2_attention_weights": attn2,
            "layer2_state": state2,
            "tens_input": tens_input,
            "tens_hidden": tens_hidden,
            "tens_output": tens_output,
            "prediction": prediction,
            "ablation": ablation,
        }
        return prediction, trace

    def parameter_audit(self) -> dict:
        parameters = list(self.parameters())
        trainable = [p for p in parameters if p.requires_grad]
        buffers = list(self.buffers())
        return {
            "parameter_count": len(parameters),
            "trainable_parameter_count": len(trainable),
            "fixed_buffer_count": len(buffers),
            "all_parameters_frozen": len(trainable) == 0,
        }
