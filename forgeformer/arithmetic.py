"""The two manually constructed arithmetic MLPs."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from .fixed import FixedLinear


class UnitsCarryMLP(nn.Module):
    """Two one-hot units digits -> one-hot units result + scalar carry."""

    def __init__(self):
        super().__init__()
        self.detector = FixedLinear(20, 100)
        self.readout = FixedLinear(100, 11)
        with torch.no_grad():
            for a in range(10):
                for b in range(10):
                    neuron = a * 10 + b
                    self.detector.weight[neuron, a] = 1.0
                    self.detector.weight[neuron, 10 + b] = 1.0
                    self.detector.bias[neuron] = -1.0
                    total = a + b
                    self.readout.weight[total % 10, neuron] = 1.0
                    self.readout.weight[10, neuron] = float(total >= 10)

    def forward(self, x: torch.Tensor):
        hidden = F.relu(self.detector(x))
        output = self.readout(hidden)
        return output, hidden


class TensCarryMLP(nn.Module):
    """Two one-hot tens digits + binary carry -> tens digit + hundreds carry."""

    def __init__(self):
        super().__init__()
        self.detector = FixedLinear(21, 200)
        self.readout = FixedLinear(200, 11)
        with torch.no_grad():
            for a in range(10):
                for b in range(10):
                    for carry in range(2):
                        neuron = (a * 10 + b) * 2 + carry
                        self.detector.weight[neuron, a] = 1.0
                        self.detector.weight[neuron, 10 + b] = 1.0
                        if carry == 0:
                            self.detector.weight[neuron, 20] = -1.0
                            self.detector.bias[neuron] = -1.0
                        else:
                            self.detector.weight[neuron, 20] = 1.0
                            self.detector.bias[neuron] = -2.0
                        total = a + b + carry
                        self.readout.weight[total % 10, neuron] = 1.0
                        self.readout.weight[10, neuron] = float(total >= 10)

    def forward(self, x: torch.Tensor):
        hidden = F.relu(self.detector(x))
        output = self.readout(hidden)
        return output, hidden
