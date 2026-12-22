import tempfile, unittest
import torch
from config import TrainConfig
from models import Network
from training import train, Cancelled
from experiments import summarize


class TestTraining(unittest.TestCase):
    def test_gradient_all_neurons(self):
        for cell in ["LIF", "IF", "Adaptive LIF", "Izhikevich"]:
            for enc in ["rate", "temporal", "population"]:
                c = TrainConfig(neuron=cell, encoding=enc, hidden=[8], steps=4)
                m = Network(12, 3, c, "SNN")
                o = m(torch.rand(4, 12))
                o.sum().backward()
                self.assertEqual(tuple(o.shape), (4, 3))
                self.assertTrue(
                    all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
                )

    def test_actual_training(self):
        with tempfile.TemporaryDirectory() as root:
            r = train(
                TrainConfig(epochs=1, limit=100, hidden=[16], steps=3, device="cpu"), root, "test"
            )
            self.assertEqual(set(r["models"]), {"ANN", "SNN"})
            self.assertEqual(r["evaluation_split"], "validation")
            self.assertIsNone(r["test_samples"])
            for m in r["models"].values():
                self.assertEqual(len(m["energy_scenarios"]), 3)
            self.assertEqual(
                r["models"]["ANN"]["parameter_count"], r["models"]["SNN"]["parameter_count"]
            )
            for m in r["models"].values():
                self.assertGreater(m["latency_ms"], 0)
                self.assertEqual(sum(map(sum, m["confusion_matrix"])), r["evaluation_samples"])
            with self.assertRaises(Cancelled):
                train(TrainConfig(), root, "cancel", cancel=lambda: True)

    def test_ci(self):
        self.assertIsNone(summarize([1])["ci95"])
        self.assertLess(summarize([1, 2, 3])["ci95"][0], 2)


if __name__ == "__main__":
    unittest.main()
