![Opsis](assets/opsis.jpeg)

# OPSIS — Homelab Intelligence Agent

Um GPT pequeno, escrito e treinado do zero, sem pesos prontos. Recebe um pedido em inglês
e sugere o comando para operar o meu servidor de casa:

    ./opsis.sh "is grafana up?"
    kubectl -n monitoring get deploy/grafana

Ele só sugere, não executa. Quase tudo é leitura; as únicas ações são reiniciar um serviço
e remover imagens de container sem uso.

Roda inteiro no `ubuntu-server` (k3s, 4 núcleos, 7 GB de RAM, sem GPU). Nada treina no Mac.

## Arquivos

| Arquivo | Papel |
|---|---|
| `codigo/modelo.py` | o GPT: atenção, blocos, geração |
| `codigo/comandos.py` | gera os pares "pedido -> comando" |
| `codigo/treinar_operador.py` | treino e prova do operador |
| `codigo/perguntar.py` | responde a um pedido |
| `codigo/testes*.py` | rodam antes de cada treino; se falharem, ele não começa |
| `codigo/conferir_comandos.py` | executa no servidor os comandos de leitura, para validá-los |
| `codigo/dados.py`, `treinar.py`, `gerar.py` | ensaio inicial com textos de Machado de Assis |
| `ollama/` | apoio temporário: cria variações das frases de treino |

## Uso (no servidor, em `~/homelab/apps/opsis`)

    kubectl apply -k .                 # inicia o treino
    ./status.sh                        # progresso, tempo restante e acerto
    ./opsis.sh "is grafana up?"       # pergunta ao melhor checkpoint

Para outra rodada, mude `RODADA` em `treino.yaml` e recrie o Job, que é imutável:

    kubectl -n opsis delete job treino && kubectl apply -k .

Com a mesma `RODADA`, o treino continua do último checkpoint.

## Enviar mudanças do Mac para o servidor

    rsync -av --exclude .git ./ ubuntu-server:homelab/apps/opsis/

## Como ler o acerto

A prova usa formas de pedir que nunca aparecem no treino, e o comando precisa sair idêntico.
Se o acerto do treino sobe e o das frases inéditas para, ele está decorando: faltam frases
variadas, não mais passos.
