"""Roda no servidor cada comando que o GPTeco pode sugerir (todos só leem)."""

import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

from comandos import todos_os_comandos


def rodar(comando):
    try:
        r = subprocess.run(["bash", "-c", comando], capture_output=True, text=True, timeout=20)
    except subprocess.TimeoutExpired:
        return comando, "tempo esgotado"
    # grep devolve 1 quando não acha nada: "nenhum erro" é resposta válida.
    ok = r.returncode == 0 or ("| grep" in comando and r.returncode == 1 and not r.stderr.strip())
    return comando, None if ok else (r.stderr.strip() or f"código {r.returncode}")[:200]


with ThreadPoolExecutor(4) as fila:
    resultados = list(fila.map(rodar, todos_os_comandos()))
falhas = [(c, e) for c, e in resultados if e]
for c, e in falhas:
    print(f"FALHOU  {c}\n        {e}")
print(f"{len(resultados) - len(falhas)} de {len(resultados)} comandos funcionam")
sys.exit(bool(falhas))
