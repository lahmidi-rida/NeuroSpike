"""Dense equivalent ANN/SNN networks and differentiable surrogate neurons."""

import torch
from torch import nn
from snntorch import surrogate, Leaky
from config import TrainConfig


def features(x, encoding):
    if encoding != "population":
        return x
    centers = torch.tensor([0.0, 0.5, 1.0], device=x.device, dtype=x.dtype)
    return torch.exp(-0.5 * ((x[..., None] - centers) / 0.22).square()).flatten(1)


def spike_input(x, t, steps, encoding):
    if encoding == "temporal":
        times = torch.floor((1 - x) * (steps - 1)).long()
        return ((times == t) & (x > 0)).to(x.dtype)
    return (torch.rand_like(x) < x).to(x.dtype)


class Network(nn.Module):
    def __init__(self, n_in, n_out, cfg: TrainConfig, kind):
        super().__init__()
        self.cfg = cfg
        self.kind = kind
        widths = [n_in * (3 if cfg.encoding == "population" else 1), *cfg.hidden, n_out]
        self.layers = nn.ModuleList(nn.Linear(a, b) for a, b in zip(widths, widths[1:]))
        self.spike = surrogate.fast_sigmoid(slope=25)
        self.cells = (
            nn.ModuleList(
                Leaky(
                    beta=cfg.decay if cfg.neuron == "LIF" else 1.0,
                    threshold=cfg.threshold,
                    spike_grad=self.spike,
                    reset_mechanism="subtract",
                    reset_delay=False,
                )
                for _ in cfg.hidden
            )
            if cfg.neuron in ("LIF", "IF") and kind == "SNN"
            else nn.ModuleList()
        )
        for i, layer in enumerate(self.layers):
            mask = (
                torch.ones_like(layer.weight)
                if cfg.sparsity == 0
                else (torch.rand_like(layer.weight) >= cfg.sparsity).float()
            )
            self.register_buffer(f"mask{i}", mask)
        self.last_events = None
        self.last_spikes = None

    def linear(self, i, x):
        layer = self.layers[i]
        # Dense masked matmul: logical sparsity does not claim physical sparse speedups.
        return (
            layer(x)
            if self.cfg.sparsity == 0
            else nn.functional.linear(x, layer.weight * getattr(self, f"mask{i}"), layer.bias)
        )

    def forward(self, x, collect=False):
        x = features(x, self.cfg.encoding)
        if self.kind == "ANN":
            for i in range(len(self.layers) - 1):
                x = torch.relu(self.linear(i, x))
            return self.linear(len(self.layers) - 1, x)
        c = self.cfg
        n = len(self.layers) - 1
        shape = (x.shape[0],)
        v = [
            x.new_full(shape + (layer.out_features,), -65.0 if c.neuron == "Izhikevich" else 0.0)
            for layer in self.layers[:-1]
        ]
        a = [torch.zeros_like(y) for y in v]
        u = [0.2 * y for y in v]
        output = 0.0
        events = x.new_zeros(())
        spikes = x.new_zeros(())
        for t in range(c.steps):
            z = spike_input(x, t, c.steps, c.encoding)
            for i in range(n):
                if collect:
                    events += (z.detach() * getattr(self, f"mask{i}").sum(0)).sum()
                current = self.linear(i, z)
                if self.cells:
                    z, v[i] = self.cells[i](current, v[i])
                elif c.neuron == "Adaptive LIF":
                    v[i] = c.decay * v[i] + current
                    th = c.threshold + a[i]
                    z = self.spike(v[i] - th)
                    v[i] = v[i] - z.detach() * th
                    a[i] = 0.95 * a[i] + c.adaptation * z
                else:
                    current = current * 18
                    for _ in range(2):
                        v[i] = torch.clamp(
                            v[i] + 0.5 * (0.04 * v[i].square() + 5 * v[i] + 140 - u[i] + current),
                            -100,
                            max(35, 30 * c.threshold + 5),
                        )
                    u[i] = u[i] + 0.02 * (0.2 * v[i] - u[i])
                    z = self.spike(v[i] - 30 * c.threshold)
                    # Differentiable spike, detached reset.
                    v[i] = v[i] * (1 - z.detach()) - 65 * z.detach()
                    u[i] = u[i] + 8 * z.detach()
                if collect:
                    spikes += z.detach().sum()
            if collect:
                events += (z.detach() * getattr(self, f"mask{n}").sum(0)).sum()
            output = output + self.linear(n, z)
        if collect:
            self.last_events = float(events.item())
            self.last_spikes = float(spikes.item())
        return output / c.steps

    def logical_macs(self):
        return sum(int(getattr(self, f"mask{i}").sum()) for i in range(len(self.layers)))

    def dense_macs(self):
        return sum(l.in_features * l.out_features for l in self.layers)
