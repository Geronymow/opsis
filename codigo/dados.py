"""Dados: baixa os livros, limpa e transforma texto em números.

O tokenizer é o mais simples que existe: cada caractere vira um número.
"""

import unicodedata
import urllib.request
from collections import Counter
from pathlib import Path

import torch

LIVROS = {54829: "Brás Cubas", 55682: "Quincas Borba", 55752: "Dom Casmurro"}
URL = "https://www.gutenberg.org/cache/epub/{0}/pg{0}.txt"


def baixar_livro(numero, pasta):
    """Baixa uma vez e tira o cabeçalho e a licença do Projeto Gutenberg."""
    arquivo = Path(pasta) / f"{numero}.txt"
    if not arquivo.exists():
        with urllib.request.urlopen(URL.format(numero), timeout=60) as resposta:
            bruto = resposta.read().decode("utf-8-sig").replace("\r\n", "\n")
        inicio = bruto.index("\n", bruto.index("*** START OF"))
        fim = bruto.index("*** END OF")
        arquivo.write_text(bruto[inicio:fim].strip(), encoding="utf-8")
    return unicodedata.normalize("NFC", arquivo.read_text(encoding="utf-8"))


class Tokenizer:
    def __init__(self, caracteres):
        self.caracteres = caracteres
        self.para_id = {c: i for i, c in enumerate(caracteres)}

    @classmethod
    def criar(cls, texto, minimo=20):
        # Caracteres raríssimos só ocupariam vocabulário: não dá para aprendê-los.
        contagem = Counter(texto)
        return cls("".join(sorted(c for c, n in contagem.items() if n >= minimo)))

    def __len__(self):
        return len(self.caracteres)

    def encode(self, texto):
        return [self.para_id[c] for c in texto if c in self.para_id]

    def decode(self, ids):
        return "".join(self.caracteres[i] for i in ids)


def carregar(pasta):
    """Devolve (tokenizer, treino, validação).

    Os 10% finais de cada livro ficam fora do treino. É neles que medimos se o
    modelo aprendeu português ou só decorou o que viu.
    """
    Path(pasta).mkdir(parents=True, exist_ok=True)
    textos = [baixar_livro(n, pasta) for n in LIVROS]
    tok = Tokenizer.criar("".join(textos))
    treino, validacao = [], []
    for texto in textos:
        ids = tok.encode(texto)
        corte = int(len(ids) * 0.9)
        treino += ids[:corte]
        validacao += ids[corte:]
    return tok, torch.tensor(treino), torch.tensor(validacao)


def sortear_lote(ids, tamanho_lote, contexto):
    """x são trechos do texto; y são os mesmos trechos, um caractere à frente."""
    inicios = torch.randint(len(ids) - contexto, (tamanho_lote,)).tolist()
    x = torch.stack([ids[i : i + contexto] for i in inicios])
    y = torch.stack([ids[i + 1 : i + contexto + 1] for i in inicios])
    return x, y
