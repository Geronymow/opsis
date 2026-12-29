"""Rodam antes de cada treino; se um falhar, o treino não começa."""

import math
import unittest

import torch

from dados import Tokenizer, sortear_lote
from modelo import GPT, Config

CFG = dict(contexto=16, camadas=2, cabecas=2, dim=32, dropout=0.0)


class Testes(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)

    def test_tokenizer_ida_e_volta(self):
        tok = Tokenizer.criar("olá, ação!", minimo=1)
        self.assertEqual(tok.decode(tok.encode("ação, olá!")), "ação, olá!")

    def test_alvo_e_o_proximo(self):
        x, y = sortear_lote(torch.arange(100), 8, 16)
        self.assertTrue(torch.equal(x + 1, y))

    def test_nao_enxerga_o_futuro(self):
        modelo = GPT(Config(vocab=10, **CFG)).eval()
        a = torch.randint(10, (1, 16))
        b = a.clone()
        b[0, 8:] = (b[0, 8:] + 1) % 10
        la, lb = modelo(a)[0], modelo(b)[0]
        self.assertTrue(torch.allclose(la[0, :8], lb[0, :8], atol=1e-6))
        self.assertFalse(torch.allclose(la[0, 8:], lb[0, 8:], atol=1e-6))

    def test_comeca_chutando(self):
        # Sem treino, a loss deve ser a de um chute uniforme: ln(vocabulário).
        x = torch.randint(50, (32, 16))
        self.assertAlmostEqual(GPT(Config(vocab=50, **CFG))(x, x)[1].item(), math.log(50), delta=0.3)

    def test_consegue_aprender(self):
        ids = torch.arange(10).repeat(50)
        modelo = GPT(Config(vocab=10, **CFG))
        ot = torch.optim.AdamW(modelo.parameters(), lr=3e-3)
        for _ in range(150):
            loss = modelo(*sortear_lote(ids, 16, 16))[1]
            ot.zero_grad()
            loss.backward()
            ot.step()
        self.assertLess(loss.item(), 0.1)


if __name__ == "__main__":
    unittest.main()
