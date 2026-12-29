"""These run before every training; if one fails, training does not start."""

import math
import unittest

import torch

from data import Tokenizer, sample_batch
from model import GPT, Config

CFG = dict(context=16, layers=2, heads=2, dim=32, dropout=0.0)


class ModelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)

    def test_tokenizer_round_trip(self):
        tok = Tokenizer.build("olá, ação!", min_count=1)
        self.assertEqual(tok.decode(tok.encode("ação, olá!")), "ação, olá!")

    def test_target_is_the_next_one(self):
        x, y = sample_batch(torch.arange(100), 8, 16)
        self.assertTrue(torch.equal(x + 1, y))

    def test_cannot_see_the_future(self):
        model = GPT(Config(vocab=10, **CFG)).eval()
        a = torch.randint(10, (1, 16))
        b = a.clone()
        b[0, 8:] = (b[0, 8:] + 1) % 10
        la, lb = model(a)[0], model(b)[0]
        self.assertTrue(torch.allclose(la[0, :8], lb[0, :8], atol=1e-6))
        self.assertFalse(torch.allclose(la[0, 8:], lb[0, 8:], atol=1e-6))

    def test_starts_by_guessing(self):
        # Untrained, the loss must be that of a uniform guess: ln(vocabulary).
        x = torch.randint(50, (32, 16))
        self.assertAlmostEqual(GPT(Config(vocab=50, **CFG))(x, x)[1].item(), math.log(50), delta=0.3)

    def test_can_learn(self):
        ids = torch.arange(10).repeat(50)
        model = GPT(Config(vocab=10, **CFG))
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
        for _ in range(150):
            loss = model(*sample_batch(ids, 16, 16))[1]
            opt.zero_grad()
            loss.backward()
            opt.step()
        self.assertLess(loss.item(), 0.1)


if __name__ == "__main__":
    unittest.main()
