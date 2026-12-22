"""Deterministic, discrete-time neural simulation with bounded STDP.

Weights and firing-rate feedback are exploratory stabilizers, not a claim
that a biological circuit implements this exact homeostatic mechanism.
"""

import base64
import numpy as np

from config import SimulationConfig


def encode(x, steps, method, rng):
    """Encode normalized features as rate, latency or Gaussian population spikes."""
    x = np.clip(np.asarray(x, dtype=np.float32), 0, 1)
    if method == "rate":
        return (rng.random((steps, *x.shape)) < x).astype(np.float32)
    if method == "temporal":
        times = np.floor((1 - x) * (steps - 1)).astype(int)
        shape = (steps,) + (1,) * x.ndim
        return ((np.arange(steps).reshape(shape) == times) & (x > 0)).astype(np.float32)
    centers = np.array([0.0, 0.5, 1.0], dtype=np.float32)
    rates = np.exp(-0.5 * ((x[..., None] - centers) / 0.22) ** 2)
    rates = rates.reshape(*x.shape[:-1], -1)
    return (rng.random((steps, *rates.shape)) < rates).astype(np.float32)


def normalize_incoming(weights, budget, floor_fraction=0.01):
    """Project each postsynaptic column to a fixed incoming budget.

    The positive floor is a small fraction of an equal-weight allocation.
    Relative weight competition is retained, while total afferent strength
    cannot collapse to zero or grow without bound. This is deliberately
    separate from the temporal STDP rule.
    """
    width = weights.shape[0]
    lower = floor_fraction * budget / width
    residual = np.maximum(weights - lower, 0)
    total = residual.sum(axis=0, keepdims=True)
    share = np.divide(
        residual,
        total,
        out=np.full_like(residual, 1.0 / width),
        where=total > 0,
    )
    return (lower + (budget - lower * width) * share).astype(np.float32)


def simulate(c: SimulationConfig):
    rng = np.random.default_rng(c.seed)
    widths = list(c.layers)
    raw_input = np.linspace(c.input_rate * 0.25, c.input_rate, widths[0], dtype=np.float32)
    inputs = encode(raw_input, c.steps, c.encoding, rng)
    widths[0] = inputs.shape[-1]
    weights = [
        normalize_incoming(rng.uniform(0.05, 0.9, (a, b)).astype(np.float32), c.synaptic_budget)
        for a, b in zip(widths, widths[1:])
    ]
    initial = [w.copy() for w in weights]
    v = [np.full(n, -65.0 if c.neuron == "Izhikevich" else 0.0, np.float32) for n in widths[1:]]
    u = [-0.2 * np.ones_like(a) * 65 for a in v]
    adapt = [np.zeros_like(a) for a in v]
    pretrace = [np.zeros(n, np.float32) for n in widths[:-1]]
    posttrace = [np.zeros(n, np.float32) for n in widths[1:]]
    # Rate estimate starts at the target; otherwise the controller would
    # rapidly reduce thresholds before any evidence of real underactivity.
    rate_ema = [np.full_like(a, c.target_rate) for a in v]
    threshold_scale = [np.ones_like(a) for a in v]
    frames = []
    decay_trace = np.exp(-1 / 20)
    for t in range(c.steps):
        spikes = [inputs[t]]
        potentials = [inputs[t]]
        (
            means,
            active_edges,
            propagation,
            thresholds,
            rate_estimates,
            weight_std,
            min_weights,
            weight_delta_means,
        ) = ([], [], [], [], [], [], [], [])
        for i, w in enumerate(weights):
            pre = spikes[-1]
            current = pre @ w
            conducting = (pre[:, None] > 0) & (w > 0)
            active_edges.append(int(np.count_nonzero(conducting)))
            propagation.append(
                base64.b64encode(np.packbits(conducting.ravel()).tobytes()).decode("ascii")
            )
            th = c.threshold * threshold_scale[i]
            if c.neuron == "Izhikevich":
                # Standard regular-spiking parameters and two half Euler steps.
                current = current * 18
                for _ in range(2):
                    v[i] += 0.5 * (0.04 * v[i] ** 2 + 5 * v[i] + 140 - u[i] + current)
                    v[i] = np.clip(v[i], -100, max(35, float(30 * th.max() + 5)))
                u[i] += 0.02 * (0.2 * v[i] - u[i])
                s = (v[i] >= 30 * th).astype(np.float32)
                observed = v[i].copy()
                v[i] = np.where(s > 0, -65, v[i])
                u[i] += 8 * s
                threshold_units = 30 * th
            else:
                beta = 1.0 if c.neuron == "IF" else c.decay
                v[i] = beta * v[i] + current
                if c.neuron == "Adaptive LIF":
                    th = th + adapt[i]
                s = (v[i] >= th).astype(np.float32)
                observed = v[i].copy()
                v[i] -= s * th
                adapt[i] = 0.95 * adapt[i] + c.adaptation * s
                threshold_units = th

            # Leaky pre/post traces exclude simultaneous spikes from the
            # ordered pair rule. Normalize the trace-driven update by its
            # time constant and fan-in for width-independent learning.
            if c.stdp:
                pretrace[i] *= decay_trace
                posttrace[i] *= decay_trace
                if c.stdp_lr > 0:
                    potentiation = np.outer(pretrace[i], s)
                    depression = np.outer(pre, posttrace[i])
                    scale = c.synaptic_budget / (20 * len(pre))
                    w += c.stdp_lr * scale * (potentiation - c.stdp_depression_ratio * depression)
                    if c.weight_normalization:
                        w[:] = normalize_incoming(w, c.synaptic_budget)
                    else:
                        np.clip(w, 0, c.synaptic_budget, out=w)
                pretrace[i] += pre
                posttrace[i] += s

            # Negative feedback on a running per-neuron firing estimate.
            # Bounded multiplicative threshold changes preserve the chosen
            # neuron equation and do not inject artificial spikes.
            rate_ema[i] = 0.95 * rate_ema[i] + 0.05 * s
            if c.homeostasis:
                threshold_scale[i] *= np.exp(c.homeostasis_lr * (rate_ema[i] - c.target_rate))
                np.clip(threshold_scale[i], 0.35, 4.0, out=threshold_scale[i])

            spikes.append(s)
            potentials.append(observed)
            thresholds.append(float(np.mean(threshold_units)))
            rate_estimates.append(float(rate_ema[i].mean()))
            means.append(float(w.mean()))
            weight_std.append(float(w.std()))
            min_weights.append(float(w.min()))
            weight_delta_means.append(float(np.abs(w - initial[i]).mean()))

        frames.append(
            {
                "t": t,
                "spikes": [a.astype(int).tolist() for a in spikes],
                "potentials": [a.round(5).tolist() for a in potentials],
                "weight_means": means,
                "weight_std": weight_std,
                "weight_delta_means": weight_delta_means,
                "min_weights": min_weights,
                "threshold_means": thresholds,
                "rate_estimates": rate_estimates,
                "synaptic_events": active_edges,
                "propagation": propagation,
            }
        )

    spike_counts = [int(sum(sum(f["spikes"][i]) for f in frames)) for i in range(len(widths))]
    tail = frames[-max(1, c.steps // 4) :]
    tail_rates = [
        sum(sum(f["spikes"][i]) for f in tail) / (len(tail) * width)
        for i, width in enumerate(widths)
    ]
    return {
        "protocol": "v2_bounded_stdp_homeostasis",
        "config": c.model_dump(),
        "widths": widths,
        "frames": frames,
        "spike_counts": spike_counts,
        "rates": [n / (c.steps * w) for n, w in zip(spike_counts, widths)],
        "tail_rates": tail_rates,
        "initial_weights": [w.tolist() for w in initial],
        "weights": [w.tolist() for w in weights],
    }


def stdp_pair(delta_ms, lr=0.015, tau=20.0, depression_ratio=1.0):
    """Unnormalized isolated pair kernel; simulator also scales and normalizes updates."""
    dt = np.asarray(delta_ms, dtype=float)
    magnitude = lr * np.exp(-np.abs(dt) / tau)
    return np.where(dt > 0, magnitude, np.where(dt < 0, -depression_ratio * magnitude, 0.0))
