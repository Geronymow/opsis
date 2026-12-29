"""Garantias do operador: leitura ou ação da lista, prova separada e cobrança só da resposta."""

import random
import re
import unittest

from comandos import ANTES, DEPOIS, RECUSA, sortear, todas_as_acoes, todos_os_comandos
from dados import Tokenizer
from treinar_operador import CARACTERES, CONTEXTO, IGNORAR, montar_lote

LEITURA = re.compile(
    r"^(kubectl (-n \S+ )?(get|logs|describe|top) |free |df |uptime$|cat /(sys|etc/os-release)|ps aux|ip -4 -br addr$"
    r"|ss -tln$|uname -r$|systemctl status |last reboot|apt list )"
)


class Testes(unittest.TestCase):
    def test_so_ensina_comandos_de_leitura(self):
        for comando in todos_os_comandos():
            self.assertRegex(comando, LEITURA)
            self.assertNotRegex(comando, r"[;&>`$]")
            for depois in comando.split("|")[1:]:
                self.assertRegex(depois.strip(), r"^(head|grep -i error)$")

    def test_acoes_sao_so_as_combinadas(self):
        for acao in todas_as_acoes():
            self.assertRegex(acao, r"^(kubectl -n [a-z-]+ rollout restart (deploy|ds)/[a-z-]+|sudo k3s crictl rmi --prune)$")
        self.assertFalse(set(todas_as_acoes()) & set(todos_os_comandos()))

    def test_todo_comando_sorteado_esta_na_lista(self):
        r = random.Random(3)
        permitidos = {re.sub(r"--tail=\d+", "--tail=N", c) for c in todos_os_comandos() + todas_as_acoes() + [RECUSA]}
        for i in range(30000):
            self.assertIn(re.sub(r"--tail=\d+", "--tail=N", sortear(r, prova=i % 2 == 0)[1]), permitidos)

    def test_prova_nao_vaza_para_o_treino(self):
        r = random.Random(0)
        prova = {sortear(r, prova=True)[0] for _ in range(5000)}
        self.assertFalse(prova & {sortear(r)[0] for _ in range(30000)})

    def test_mesmo_pedido_nunca_tem_duas_respostas(self):
        r, vistos = random.Random(0), {}
        for _ in range(60000):
            pedido, comando = sortear(r)
            self.assertEqual(vistos.setdefault(pedido, comando), comando, pedido)

    def test_cobra_so_a_resposta(self):
        tok = Tokenizer(CARACTERES)
        _, y = montar_lote([("uptime", "uptime"), ("show the uptime", "uptime")], tok)
        for linha in y:
            self.assertEqual(tok.decode([i for i in linha.tolist() if i != IGNORAR]), "uptime\n")

    def test_cabe_no_contexto(self):
        r = random.Random(0)
        self.assertLessEqual(max(len(p) + len(c) + 2 for p, c in (sortear(r) for _ in range(30000))), CONTEXTO)


if __name__ == "__main__":
    unittest.main()
