# -*- coding: utf-8 -*-
import importlib.util
import unittest
from pathlib import Path

from agent.model.runtime import DEFAULT_CKPT

HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_CKPT = Path(DEFAULT_CKPT).is_file()


@unittest.skipUnless(HAS_TORCH and HAS_CKPT, "需要 PyTorch 与 sft_best.pt")
class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from agent.model.runtime import LocalChatModel
        cls.model = LocalChatModel.get(device="cpu", max_new=24)
        cls.model.load()

    def test_metadata(self):
        info = self.model.info
        self.assertGreater(info.params, 1_000_000)
        self.assertEqual(info.d_model, 192)
        self.assertEqual(info.layers, 4)

    def test_generation_returns_text(self):
        generation = self.model.generate("什么是 NLP？", max_new=24)
        self.assertIsInstance(generation.text, str)
        self.assertGreaterEqual(generation.latency_ms, 0)
        self.assertNotIn("<|end|>", generation.text)


if __name__ == "__main__":
    unittest.main()
