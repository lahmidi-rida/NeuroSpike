"""Transparent analytical energy sensitivity, not hardware power measurement."""


def energy_sensitivity(model, cfg, kind, events):
    """Arithmetic costs and illustrative state/weight-access scenarios.

    Costs (pJ) are assumptions rather than measured platform values.
    The lower scenario assumes weights reused locally. The high scenario
    charges each logical weight use. Neither estimates actual cache traffic.
    Bias, activation, encoding and update work remain approximate.
    """
    snn = kind == "SNN"
    steps = cfg.steps if snn else 1
    # LIF/IF can differ substantially from Izhikevich; count update sites,
    # with a transparent approximate scalar operation count per site.
    updates = sum(cfg.hidden) * steps
    per_update = {"LIF": 5, "IF": 4, "Adaptive LIF": 9, "Izhikevich": 18}[cfg.neuron] if snn else 1
    input_dim = model.layers[0].in_features
    encoding_sites = input_dim * steps if snn else 0
    # Bias add + readout accumulation + (only SNN) logical encoding site.
    readout_ops = model.layers[-1].out_features * steps * (2 if snn else 1)
    extra_ops = updates * per_update + readout_ops + encoding_sites
    # One local read/write pair per state update. Izhikevich/ALIF store two states.
    state_words = updates * (4 if snn and cfg.neuron in ("Adaptive LIF", "Izhikevich") else 2)
    synaptic_uses = float(events) if snn else model.logical_macs()
    arithmetic = synaptic_uses * (0.9 if snn else 4.6)
    scenarios = []
    for label, access_pj, weight_accesses in [
        ("Local reuse (assumed)", 0.5, model.logical_macs()),
        ("Per-use memory (assumed)", 5.0, synaptic_uses),
        ("Expensive memory (assumed)", 20.0, synaptic_uses),
    ]:
        # 1 pJ/extra scalar op is illustrative, not a technology calibration.
        subtotal = arithmetic + extra_ops + (weight_accesses + state_words) * access_pj
        scenarios.append(
            {
                "scenario": label,
                "assumed_word_access_pj": access_pj,
                "assumed_weight_word_accesses": weight_accesses,
                "assumed_state_word_accesses": state_words,
                "estimated_total_pj": subtotal,
            }
        )
    return {
        "neuron_update_sites": updates,
        "approx_extra_scalar_ops": extra_ops,
        "assumed_state_word_accesses": state_words,
        "energy_scenarios": scenarios,
        "energy_estimate_kind": "arithmetic-only subtotal; scenarios are illustrative, not measured",
    }
