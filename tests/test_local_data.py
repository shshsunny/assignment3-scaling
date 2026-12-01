"""These checks also run with unittest without loading the hosted API fixtures."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from cs336_scaling.local.prepare import prepare
from cs336_scaling.local.train import EXAMPLE, load_stream, token_window
from cs336_scaling.schemas import TrainingConfig


class LocalDataTest(unittest.TestCase):
    def test_split_boundary_and_targets(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "corpus"
            documents = iter([[8] * (2**18 + 5), list(range(12)), list(range(12, 19))])
            prepare(output, 16, documents, {})
            val = load_stream(output, "validation", 2**18)
            self.assertTrue(np.all(val == 8))
            data = load_stream(output, "train", 16)
            for start in (0, 8):
                x, y = token_window(data, start, 8, 4, 2, 32)
                self.assertEqual(x.shape, (1, 2, 4))
                np.testing.assert_array_equal(x.ravel(), np.arange(start, start + 8))
                np.testing.assert_array_equal(y.ravel(), x.ravel() + 1)
            del data, val
            self.assertEqual(
                json.loads((output / "manifest.json").read_text())["train"]["tokens"],
                17,
            )
            with self.assertRaises(FileExistsError):
                prepare(output, 16, iter([]), {})
            with self.assertRaises(ValueError):
                load_stream(output, "train", 17)

    def test_failed_prepare_can_retry(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "corpus"
            with self.assertRaisesRegex(ValueError, "Input exhausted"):
                prepare(output, 4, iter([[1, 2]]), {})
            self.assertFalse(output.exists())
            prepare(output, 4, iter([[1] * (2**18 + 1), [2] * 5]), {})
            self.assertTrue(output.is_dir())

    def test_out_of_vocab_label(self):
        with self.assertRaisesRegex(ValueError, "Token ID"):
            token_window(np.array([0, 1, 2, 3, 4]), 0, 4, 4, 1, 4)

    def test_example(self):
        config = TrainingConfig.model_validate_json(EXAMPLE.read_text())
        self.assertEqual(config.total_optimizer_steps, 256)
        self.assertEqual(config.optimizer_config.__class__.__name__, "AdamWConfig")
