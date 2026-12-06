"""Verifica as evidências públicas e refaz as análises da edição 9.2C."""
import argparse
import ast
import csv
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.stats import binomtest


PASTA = Path(__file__).resolve().parent
EVIDENCIAS = PASTA / "evidencias"
PADRAO_SAIDA = PASTA.parents[1] / "outputs" / "9_2C"
ANONIMA = "BASE_ANONIMIZADA_n238_v2_faixas.csv"
DIMENSOES = "D22_scored.csv"
ESCORES = "scored_238.csv"
ARQUIVOS = ("simulacoes", "artigo", "mice", "rf", "complementos", "controle_r5", "controle_r51")


def ler(arquivo):
    return json.loads(arquivo.read_text(encoding="utf-8"))


def assinatura(arquivo):
    with arquivo.open("rb") as origem:
        return hashlib.file_digest(origem, "sha256").hexdigest()


def exigir(condicao, mensagem):
    if not condicao:
        raise ValueError(mensagem)


def comparar(esperado, atual, campo, tolerancia=1e-7):
    """Compara toda a estrutura. Inteiros, campos de texto e listas devem coincidir."""
    if isinstance(esperado, dict):
        exigir(isinstance(atual, dict) and esperado.keys() == atual.keys(), f"Campos divergentes em {campo}")
        for chave, valor in esperado.items():
            comparar(valor, atual[chave], f"{campo}/{chave}", tolerancia)
    elif isinstance(esperado, list):
        exigir(isinstance(atual, list) and len(esperado) == len(atual), f"Comprimento divergente em {campo}")
        for i, (antigo, novo) in enumerate(zip(esperado, atual)):
            comparar(antigo, novo, f"{campo}/{i}", tolerancia)
    elif isinstance(esperado, float):
        exigir(isinstance(atual, (float, int)) and math.isclose(esperado, atual, rel_tol=0, abs_tol=tolerancia),
               f"Resultado divergente em {campo}")
    else:
        exigir(atual == esperado, f"Valor divergente em {campo}")


def conferir_nulos(pasta_nova=None):
    resumo = ler(EVIDENCIAS / "simulacoes.json")
    exigir(resumo["B"] == 10_000, "Número de réplicas incorreto")
    exigir(set(resumo["cenarios"]) == {"principal", "C6a", "C6b", "C6c", "C6d"}, "Faltam cenários")
    maior_diferenca = 0.0
    for nome, caso in resumo["cenarios"].items():
        codigos = ("G2", "G3", "C2", "C3") if nome == "principal" else ("C2", "C3")
        exigir(set(caso["recontagem"]) == set(codigos), f"Combinações incompletas em {nome}")
        for codigo in codigos:
            nome_ref = f"null{codigo}_B10000.npy" if nome == "principal" else f"{nome}_{codigo}.npy"
            vetor = np.load(EVIDENCIAS / "nulos" / nome_ref, allow_pickle=False)
            if pasta_nova is not None:
                recalculado = np.load(pasta_nova / f"{nome}_{codigo}.npy", allow_pickle=False)
                np.testing.assert_allclose(recalculado, vetor, atol=1e-10, rtol=0, equal_nan=False)
                maior_diferenca = max(maior_diferenca, float(np.max(np.abs(vetor - recalculado))))
                vetor = recalculado
            exigir(vetor.shape == (resumo["B"],) and np.isfinite(vetor).all(), f"Vetor inválido {nome}/{codigo}")
            observada = caso["observada"][int(codigo[-1]) - 2]
            b = int(np.count_nonzero(vetor >= observada))
            intervalo = binomtest(b, len(vetor)).proportion_ci()
            medidas = {"b": b, "p": (b + 1) / (len(vetor) + 1), "P95": float(np.quantile(vetor, .95)),
                       "IC95": [intervalo.low, intervalo.high]}
            comparar(caso["recontagem"][codigo], medidas, f"{nome}/{codigo}", 1e-10)
    # Os vetores antigos de C6 não estão disponíveis. Confrontamos as decisões com a tabela arquivada.
    with (PASTA / "referencia/sensibilidades_C6_arquivadas.csv").open(encoding="utf-8", newline="") as fonte:
        historico = list(csv.DictReader(fonte))
    combinacoes = {(linha["cenario"], linha["K"]) for linha in historico}
    esperadas = {(c, k) for c in ("C6a", "C6b", "C6c", "C6d") for k in ("2", "3")}
    exigir(len(historico) == 8 and combinacoes == esperadas, "Tabela histórica C6 incompleta")
    for linha in historico:
        p_arquivado = (int(linha["excedencias_tabela_historica"]) + 1) / (int(linha["B"]) + 1)
        novo = resumo["cenarios"][linha["cenario"]]["recontagem"]["C" + linha["K"]]["p"]
        exigir((p_arquivado < .05) == (novo < .05), "A decisão nominal diverge da tabela histórica.")
    return maior_diferenca


def conferir_chaves():
    # As sete chaves são literais do pipeline histórico. Lemos a sintaxe sem executar o script.
    esperado = ler(EVIDENCIAS / "chaves.json")
    origem = PASTA.parents[1] / "src" / "pipeline_final.py"
    arvore = ast.parse(origem.read_text(encoding="utf-8-sig"))
    encontradas = {}
    for instrucao in arvore.body:
        if isinstance(instrucao, ast.Assign) and isinstance(instrucao.targets[0], ast.Name):
            nome = instrucao.targets[0].id
            if nome in esperado:
                valor = ast.literal_eval(instrucao.value)
                encontradas[nome] = sorted(valor) if isinstance(valor, set) else valor
    comparar(esperado, encontradas, "chaves de escoragem")


def verificar():
    manifesto = ler(PASTA / "SHA256.json")
    for nome, esperado in manifesto.items():
        arquivo = PASTA / nome
        exigir(arquivo.is_file() and assinatura(arquivo) == esperado, f"Arquivo ausente ou modificado: {nome}")
    conferir_chaves()
    conferir_nulos()
    with (PASTA / "referencia" / "lpa_gmm_K1a5.csv").open(encoding="utf-8-sig", newline="") as tabela:
        bic_antigo = {(linha["cov"], int(linha["K"])): float(linha["BIC"]) for linha in csv.DictReader(tabela)}
    grade = ler(EVIDENCIAS / "artigo.json")["BIC_22D"]
    exigir(len(grade) == len(bic_antigo) == 20, "Grade de BIC incompleta")
    for linha in grade:
        comparar(bic_antigo[linha["cov"], linha["K"]], linha["BIC"], "BIC em 22 dimensões")
    print(f"Integridade de {len(manifesto)} arquivos confirmada. Recontados 12 vetores e conferidos 20 BICs.")


def executar(script, argumentos, stdout=None):
    ambiente = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8",
                "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1"}
    print(f"Executando {script}...", flush=True)
    subprocess.run([sys.executable, str(PASTA / "analises" / (script + ".py")), *map(str, argumentos)],
                   env=ambiente, check=True, stdout=stdout)


def comparar_saidas(saida, fontes):
    for nome in ARQUIVOS:
        antigo = ler(EVIDENCIAS / (nome + ".json"))
        novo = ler(saida / (nome + ".json"))
        if nome in {"mice", "controle_r5", "controle_r51"}:
            # O ambiente é registrado por execução. A comparação incide sobre os resultados e as entradas.
            antigo.pop("ambiente")
            novo.pop("ambiente")
        if nome == "mice":
            # Na primeira execução as chaves foram lidas do pipeline original. Aqui usamos a extração literal.
            origens = novo.pop("entradas_SHA256")
            referencia = antigo.pop("entradas_SHA256")
            esperadas = {fonte: fontes[fonte] for fonte in ("BANCO_DE_DADOS_REFORMADO.csv", "USP.CSV", ANONIMA, DIMENSOES)}
            comparar(esperadas, {k: v for k, v in referencia.items() if k != "pipeline_final.py"}, "entradas históricas MICE")
            comparar({**esperadas, "chaves.json": assinatura(EVIDENCIAS / "chaves.json")}, origens, "entradas MICE")
        comparar(antigo, novo, nome)


def analises(dados, saida, jobs, fontes):
    nulos = saida / "nulos"
    executar("simular", ["--dados", dados, "--saida", nulos, "--jobs", jobs])
    (nulos / "resumo.json").replace(saida / "simulacoes.json")
    argumentos = ["--dimensoes", dados / DIMENSOES, "--anonima", dados / ANONIMA, "--escores", dados / ESCORES]
    for script, nome in [("controle_r5", "controle_r5"), ("verificar_r51", "controle_r51")]:
        executar(script, [*argumentos, "--saida", saida / (nome + ".json")])
    with (saida / "mice.json").open("wb") as destino:
        executar("reproduzir_mice_e_ordem", ["--reformado", dados / "BANCO_DE_DADOS_REFORMADO.csv",
                 "--usp", dados / "USP.CSV", "--anonima", dados / ANONIMA, "--pipeline", EVIDENCIAS / "chaves.json",
                 "--d22", dados / DIMENSOES], stdout=destino)
    for script, nome in [("artigo", "artigo"), ("complementos", "complementos"), ("modelo_substituto", "rf")]:
        executar(script, ["--dados", dados, "--saida", saida / (nome + ".json")])
    comparar_saidas(saida, fontes)
    diferenca = conferir_nulos(nulos)
    registro = {"fontes_conferidas": len(fontes), "saidas_conferidas": list(ARQUIVOS), "bases_simuladas": 60_000,
                "ajustes_kmeans_nulos": 120_000, "vetores_conferidos": 12, "desvio_maximo_vetores": diferenca}
    (saida / "verificacao.json").write_text(json.dumps(registro, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def recalcular(dados, destino, jobs):
    dados = dados.expanduser().resolve()
    destino = destino.expanduser().resolve()
    fontes = ler(EVIDENCIAS / "fontes_privadas_sha256.json")
    for nome, referencia in fontes.items():
        arquivo = dados / nome
        exigir(arquivo.is_file() and assinatura(arquivo) == referencia, f"Fonte ausente ou com SHA-256 divergente: {nome}")
    exigir(not destino.is_relative_to(dados) and not dados.is_relative_to(destino), "Escolha uma saída separada dos dados.")
    exigir(not destino.is_relative_to(PASTA), "A pasta de saída deve ficar fora das referências da auditoria.")
    exigir(not destino.exists(), f"A saída já existe. Informe uma pasta nova: {destino}")
    destino.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="auditoria-", dir=destino.parent) as temp:
        saida = Path(temp) / "resultados"
        saida.mkdir()
        analises(dados, saida, jobs, fontes)
        saida.rename(destino)
    print("Análises reproduzidas e conferidas.", destino / "verificacao.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    comandos = parser.add_subparsers(dest="comando", required=True)
    comandos.add_parser("verificar", help="conferir o material público, sem acesso a dados individuais")
    completo = comandos.add_parser("recalcular", help="refazer as análises com as seis fontes de acesso controlado")
    completo.add_argument("--dados", required=True, type=Path)
    completo.add_argument("--saida", default=PADRAO_SAIDA, type=Path)
    completo.add_argument("--jobs", type=int, default=4, choices=range(1, 65), metavar="1-64")
    args = parser.parse_args()
    verificar()
    if args.comando == "recalcular":
        recalcular(args.dados, args.saida, args.jobs)


if __name__ == "__main__":
    main()
