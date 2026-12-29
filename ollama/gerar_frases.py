"""Pede ao Ollama novas formas de dizer cada pedido. O comando certo não muda.

As frases da prova nunca são mostradas a ele e são descartadas se aparecerem.
Resultado em /dados/frases.json: precisa de revisão humana antes do treino.
"""

import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

from comandos import ACOES_GERAIS, ACOES_SERVICO, GERAIS, POR_SERVICO, RECUSAR_GERAL, RECUSAR_SERVICO, normalizar, separar

SAIDA = Path("/dados/frases.json")
FORMATO = {"type": "object", "required": ["sentences"],
           "properties": {"sentences": {"type": "array", "items": {"type": "string"}, "minItems": 15, "maxItems": 15}}}


def treino_acabou():
    consulta = urllib.parse.urlencode({"query": 'treino_passo{rodada="operador-1"} < on(rodada) treino_passos_alvo'})
    with urllib.request.urlopen("http://prometheus.monitoring:9090/api/v1/query?" + consulta, timeout=10) as r:
        return not json.load(r)["data"]["result"]


def pedir(comando, exemplos, threads=4):
    marcas = [m for m in ("SERVICE", "NUMBER") if any(m in e for e in exemplos)]
    regra = f"- Every sentence must contain the placeholder {' and '.join(marcas)} exactly as written, once.\n" if marcas else ""
    texto = (
        "A person is writing a request to the assistant that manages their Linux server.\n"
        "All of these requests mean the same thing:\n" + "".join(f"- {e}\n" for e in exemplos)
        + (f"The request is answered by running: {comando}\n" if comando else "")
        + "\nWrite 15 different ways to make this same request. Rules:\n"
        "- Complete, polite and natural English sentences: questions or requests.\n"
        "- No slang and no abbreviations. Never mention the command itself.\n"
        "- Keep exactly the same meaning. At most 12 words each.\n"
        "- Vary the verbs and the sentence structure.\n" + regra
    )
    corpo = {"model": "qwen3:4b", "prompt": texto, "stream": False, "think": False, "format": FORMATO,
             "options": {"temperature": 0.9, "num_thread": threads, "num_predict": 700}}
    req = urllib.request.Request("http://ollama.ollama:11434/api/generate", json.dumps(corpo).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as r:
        return json.loads(json.load(r)["response"])["sentences"], marcas


def intencoes():
    for grupo in (POR_SERVICO, ACOES_SERVICO, ACOES_GERAIS, GERAIS):
        for comando, frases in grupo.items():
            yield comando, comando.format(ns="NAMESPACE", o="SERVICE", n="NUMBER"), frases
    yield "RECUSAR_SERVICO", "", RECUSAR_SERVICO


def filtrar(novas, marcas, proibidas):
    boas = []
    for f in novas:
        if any(f.count(m) != 1 for m in marcas) or not 3 <= len(f.split()) <= 16 or "kubectl" in f.lower():
            continue
        chave = normalizar(f)
        if chave not in proibidas:
            proibidas.add(chave)
            f = re.sub(r"\b[Tt]he SERVICE\b", "SERVICE", f)   # "the Grafana" não existe
            boas.append(f.replace("SERVICE", "{s}").replace("NUMBER", "{n}"))
    return boas


def baixar_modelo():
    """Espera o Ollama subir e baixa o modelo; repetir não baixa de novo."""
    for _ in range(120):
        try:
            req = urllib.request.Request("http://ollama.ollama:11434/api/pull",
                                         json.dumps({"model": "qwen3:4b", "stream": False}).encode())
            with urllib.request.urlopen(req, timeout=3600) as r:
                print("modelo:", json.load(r).get("status"))
                return
        except OSError as erro:
            print("aguardando o Ollama:", erro)
            time.sleep(15)
    raise SystemExit("Ollama não respondeu")


def main():
    baixar_modelo()
    trocar = lambda f: f.format(s="SERVICE", n="NUMBER")
    proibidas = {normalizar(trocar(f)) for _, _, fs in intencoes() for f in fs}   # inclui a prova
    proibidas |= {normalizar(f) for f in RECUSAR_GERAL}
    prontas = json.loads(SAIDA.read_text()) if SAIDA.exists() else {}
    for chave, comando, frases in intencoes():
        if chave in prontas:
            continue
        # A primeira intenção é uma amostra, com pouca CPU; o resto espera o treino.
        amostra = not prontas
        if not amostra and not treino_acabou():
            print("aguardando o fim do treino")
            while not treino_acabou():
                time.sleep(30)
        inicio = time.time()
        exemplos = [trocar(f) for f in separar(frases, False)]
        for tentativa in range(5):
            try:
                novas, marcas = pedir(comando, exemplos, threads=1 if amostra else 4)
                break
            except (OSError, ValueError) as erro:   # Ollama caiu ou devolveu JSON cortado
                print("tentando de novo:", erro)
                time.sleep(20)
        else:
            raise SystemExit("Ollama falhou 5 vezes seguidas")
        prontas[chave] = filtrar(novas, marcas, proibidas)
        SAIDA.write_text(json.dumps(prontas, indent=1))
        print(f"{len(prontas[chave]):2d}/15 aceitas em {time.time() - inicio:.0f}s  {chave}")
    print("total:", sum(map(len, prontas.values())))


if __name__ == "__main__":
    main()
