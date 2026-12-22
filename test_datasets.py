import tempfile, unittest
from pathlib import Path
import numpy as np
from datasets import nmnist_binary, validate_arrays, load_data, partition_indices


class TestDatasets(unittest.TestCase):
    def test_event_binary(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "events.bin"
            # Two ON events at (1,2), one OFF at (3,4), timestamp overflow marker.
            p.write_bytes(bytes([1, 2, 128, 0, 1, 1, 2, 128, 0, 2, 3, 4, 0, 0, 3, 0, 240, 0, 0, 0]))
            image = nmnist_binary(p).reshape(34, 34, 2)
            self.assertEqual(image[1, 2, 1], 1)
            self.assertEqual(image[3, 4, 0], 0.5)
            self.assertAlmostEqual(float(image.sum()), 1.5)

    def test_custom_validation(self):
        x = np.ones((100, 4))
        y = np.arange(100) % 2
        X, Y = validate_arrays(x, y)
        self.assertEqual(X.shape, (100, 4))
        with self.assertRaises(ValueError):
            validate_arrays(x, np.zeros(100))
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "datasets"
            p.mkdir()
            np.savez(p / "mine.npz", X=x, y=y)
            xtr, ytr, xte, yte, classes, split = load_data("mine", d, 100, 42)
            self.assertEqual((len(ytr), len(yte), classes), (67, 8, 2))
            test = load_data("mine", d, 100, 42, evaluation_split="test")
            self.assertEqual(len(test[3]), 25)
            self.assertEqual(split["fit_index_sha256"], test[-1]["fit_index_sha256"])

    def test_partition_disjoint_and_repeatable(self):
        y = np.arange(1000) % 10
        a, b = partition_indices(y, 1000, 2026, 0.1)
        self.assertEqual((len(a), len(b)), (900, 100))
        self.assertFalse(set(a) & set(b))
        c, d = partition_indices(y, 1000, 2026, 0.1)
        np.testing.assert_array_equal(a, c)
        np.testing.assert_array_equal(b, d)
