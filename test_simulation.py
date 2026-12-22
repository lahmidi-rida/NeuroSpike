import unittest
import numpy as np
from config import SimulationConfig
from simulation import encode, simulate, stdp_pair


class TestSimulation(unittest.TestCase):
    def test_models(self):
        for neuron in ["LIF", "IF", "Izhikevich", "Adaptive LIF"]:
            c = SimulationConfig(neuron=neuron, steps=40)
            r = simulate(c)
            self.assertEqual(r, simulate(c))
            self.assertEqual(len(r["frames"]), 40)
            self.assertTrue(all(np.isfinite(p).all() for f in r["frames"] for p in f["potentials"]))
            self.assertGreater(r["spike_counts"][0], 0)

    def test_encoding(self):
        x = np.array([0.0, 0.5, 1.0])
        for method, w in [("rate", 3), ("temporal", 3), ("population", 9)]:
            a = encode(x, 20, method, np.random.default_rng(4))
            self.assertEqual(a.shape, (20, w))
            self.assertTrue(np.isin(a, [0, 1]).all())
        self.assertEqual(encode(x, 20, "temporal", np.random.default_rng(0)).sum(), 2)

    def test_stdp(self):
        self.assertGreater(stdp_pair(10), 0)
        self.assertLess(stdp_pair(-10), 0)
        r = simulate(SimulationConfig(stdp=False))
        self.assertEqual(r["initial_weights"], r["weights"])

    def test_no_input(self):
        r = simulate(SimulationConfig(input_rate=0, encoding="rate", neuron="LIF"))
        self.assertEqual(sum(r["spike_counts"]), 0)


class TestStability(unittest.TestCase):
    def test_default_no_collapse(self):
        for seed in [42, 43, 44, 45, 46]:
            for steps in [100, 400]:
                cfg = SimulationConfig(steps=steps, input_rate=0.7, seed=seed, stdp=True)
                r = simulate(cfg)
                self.assertLess(r["rates"][1], 0.8)
                self.assertGreater(r["tail_rates"][-1], 0.05)
                for initial, w in zip(r["initial_weights"], r["weights"]):
                    self.assertTrue(np.min(w) > 0)
                    np.testing.assert_allclose(np.sum(w, axis=0), cfg.synaptic_budget, atol=1e-5)
                    self.assertGreater(np.abs(np.array(w) - np.array(initial)).mean(), 0)

    def test_zero_rate_control_preserves_weights(self):
        r = simulate(SimulationConfig(stdp=True, stdp_lr=0))
        self.assertEqual(r["initial_weights"], r["weights"])


if __name__ == "__main__":
    unittest.main()
