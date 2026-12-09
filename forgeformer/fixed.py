"""Fixed-weight building blocks. All matrices are buffers, not parameters."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class FixedLinear(nn.Module):
    """A linear map whose weights are explicitly assigned and never trained."""

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.register_buffer("weight", torch.zeros(out_features, in_features))
        self.register_buffer("bias", torch.zeros(out_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight, self.bias)


class FixedRoutingHead(nn.Module):
    """One manually specified attention route with explicit Q/K/V/O maps.

    A head reads one source position for one destination position. The query
    and key projections are explicit zero matrices; the one-key attention
    mask makes softmax([score]) exactly [1], independent of the score.
    V and O are manually wired to copy a chosen source feature slice into a
    chosen destination feature slice.
    """

    def __init__(
        self,
        d_model: int,
        source_position: int,
        destination_position: int,
        source_start: int,
        source_end: int,
        destination_start: int,
        destination_end: int,
        head_dim: int | None = None,
    ):
        super().__init__()
        width = source_end - source_start
        if width != destination_end - destination_start:
            raise ValueError("Source and destination feature slices must have equal width")
        self.d_model = d_model
        self.head_dim = head_dim or d_model
        self.source_position = source_position
        self.destination_position = destination_position
        self.source_start = source_start
        self.source_end = source_end
        self.destination_start = destination_start
        self.destination_end = destination_end

        # Shapes follow conventional row-vector projection convention:
        # q = x @ Wq.T, k = x @ Wk.T, v = x @ Wv.T, out = v @ Wo.T.
        self.register_buffer("W_q", torch.zeros(self.head_dim, d_model))
        self.register_buffer("W_k", torch.zeros(self.head_dim, d_model))
        self.register_buffer("W_v", torch.zeros(self.head_dim, d_model))
        self.register_buffer("W_o", torch.zeros(d_model, self.head_dim))

        # Select the source slice into the first `width` value channels, then
        # write those channels into the destination slice.
        for offset in range(width):
            self.W_v[offset, source_start + offset] = 1.0
            self.W_o[destination_start + offset, offset] = 1.0

    def forward(self, x: torch.Tensor):
        # x: [batch, sequence, d_model]
        query_state = x[:, self.destination_position, :]
        key_state = x[:, self.source_position, :]
        value_state = x[:, self.source_position, :]

        q = F.linear(query_state, self.W_q)
        k = F.linear(key_state, self.W_k)
        v = F.linear(value_state, self.W_v)

        scores = (q * k).sum(dim=-1, keepdim=True) / (self.head_dim ** 0.5)
        # The mask admits exactly one key, so this softmax is exactly 1.
        attention_weights = torch.softmax(scores, dim=-1)
        projected = F.linear(v * attention_weights, self.W_o)

        result = torch.zeros_like(x)
        result[:, self.destination_position, :] = projected
        return result, attention_weights


class FixedMultiHeadAttention(nn.Module):
    """Collection of independent, fixed single-source routing heads."""

    def __init__(self, d_model: int, routes: list[tuple[int, int, int, int, int, int]]):
        super().__init__()
        self.heads = nn.ModuleList([
            FixedRoutingHead(d_model, *route) for route in routes
        ])

    def forward(self, x: torch.Tensor, disabled_heads: set[int] | None = None):
        disabled_heads = disabled_heads or set()
        output = torch.zeros_like(x)
        weights = []
        for head_index, head in enumerate(self.heads):
            if head_index in disabled_heads:
                weights.append(x.new_zeros((x.shape[0], 1)))
                continue
            head_output, head_weights = head(x)
            output = output + head_output
            weights.append(head_weights)
        return output, weights
