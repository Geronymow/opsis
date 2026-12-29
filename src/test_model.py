"""These run before every training; if one fails, training does not start."""

import math
import random
import unittest

import torch

from model import GPT, Config
from tokenizer import Tokenizer

CFG = dict(context=16, layers=2, heads=2, dim=32, dropout=0.0)


class ModelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)

    def test_tokenizer_round_trip(self):
        tok = Tokenizer("\n abcdefghijklmnopqrstuvwxyz")
        self.assertEqual(tok.decode(tok.encode("is grafana up\n")), "is grafana up\n")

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
        ids = torch.arange(10).repeat(4)   # 0 1 2 ... 9 0 1 2 ...
        model = GPT(Config(vocab=10, **CFG))
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
        for _ in range(150):
            chunks = torch.stack([ids[s : s + 17] for s in torch.randint(10, (16,)).tolist()])
            loss = model(chunks[:, :-1], chunks[:, 1:])[1]
            opt.zero_grad()
            loss.backward()
            opt.step()
        self.assertLess(loss.item(), 0.1)

    def test_text_windows_predict_the_next_character(self):
        from train import CONTEXT, text_batch
        ids = torch.arange(500) % 90
        x, y = text_batch(ids, random.Random(0), 4)
        self.assertEqual(tuple(x.shape), (4, CONTEXT))
        self.assertTrue(torch.equal(x[:, 1:], y[:, :-1]))

    def test_learning_rate_restarts_for_each_phase(self):
        import train
        train.PRETRAIN, train.STEPS = 1000, 2000
        self.assertAlmostEqual(train.learning_rate(0), train.learning_rate(1000))
        self.assertLess(train.learning_rate(999), train.learning_rate(1100))

    def test_corpus_is_written_like_requests(self):
        from corpus import docs_text, paragraphs
        page = "---\ntitle: Pods\n---\nA *Pod* is the [smallest unit](/docs/x/) you can\ndeploy in Kubernetes.\n\n```\nkubectl get pods\n```\n\n## Usage\n"
        self.assertEqual(list(paragraphs(docs_text(page))), ["a pod is the smallest unit you can deploy in kubernetes"])


if __name__ == "__main__":
    unittest.main()
