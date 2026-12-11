<div align="center">

# Perfis ou dimensões?

**Perfis de K-Means testados contra modelos nulos realistas: regulação emocional, esquemas
emocionais e sofrimento psicológico (DASS-21) em uma amostra comunitária brasileira recrutada online**

[![Licença: MIT](https://img.shields.io/badge/licen%C3%A7a-MIT-1F3A5F)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/python-3.12-1F3A5F)](requirements.txt)
[![Reprodução verificada](https://img.shields.io/badge/reprodu%C3%A7%C3%A3o-SHA--256%20verificada-D9822B)](#reproduzir)
[![English](https://img.shields.io/badge/read%20in-English-5B6770)](README.md)

<img src="results/figures/hero_severity_axis.svg" alt="Gráfico de pontos com os 238 participantes ao longo do primeiro componente principal de 22 dimensões de regulação emocional. O perfil de menor sofrimento aparece em azul, à esquerda, e o de maior sofrimento em âmbar, à direita, separados por uma única fronteira do K-Means." width="100%">

</div>

O K-Means sempre devolve grupos, mesmo quando os dados formam um contínuo. Este
repositório pergunta se dois "perfis" de regulação emocional encontrados em 238
adultos brasileiros são mais do que um corte em um único eixo de gravidade. A
resposta vem dos testes que essa pergunta exige: modelos nulos que preservam a
forma das distribuições dos escores, modelos de mistura, estabilidade,
comparação fora da amostra com escores contínuos e uma simulação do que o
delineamento conseguiria detectar.

## Principais resultados

|  | Resultado |
|---|---|
| **Perfis** | Dois perfis de K-Means (n = 135 e 103) diferem fortemente na DASS-21 (r bisserial por postos = 0,64–0,68); 80–84% do perfil de maior sofrimento atingem a faixa moderada em cada subescala, contra 23–36% do outro. |
| **Estrutura** | A silhueta (0,21) supera um nulo gaussiano (p = 0,013), mas não um nulo de cópula que mantém as distribuições observadas dos escores (p = 0,146). O BIC nunca seleciona duas classes. |
| **Um eixo** | Um corte no primeiro componente principal reproduz as 238 atribuições. Como escore contínuo, esse componente explica mais variância fora da amostra que o perfil em todos os desfechos (ΔR² = 0,14 em depressão; IC 95% corrigido 0,06–0,21). |
| **Esquemas emocionais** | Somar o total da LESS-II à DERS aumenta o R² fora da amostra em depressão em 0,094 (IC 95% corrigido 0,026–0,161). |
| **O que o teste enxerga** | Em populações simuladas com as marginais e correlações observadas, grupos latentes que diferem na gravidade geral só são detectados em pelo menos 90% das vezes a partir de uma separação d = 3 (44% em d = 2,5; 7% ou menos com d ≤ 2). Grupos que diferem no padrão, com a mesma gravidade, nunca são recuperados, até d = 5. A silhueta observada é a mediana para d ≈ 2: os dados não distinguem um contínuo de grupos moderadamente separados. |
| **Robustez** | Ninguém atendeu ao critério de resposta descuidada; excluir os quatro participantes com um único indicador não muda nada (ARI = 1,00). A associação se mantém só em 2021, em mulheres e em homens, sem interação perfil × gênero. |

Todos os números estão em [`results/`](results) e são regenerados por
`reproduce.py`.

## Estrutura

```
config/      study.yaml (todas as constantes) · instruments.json (chaves dos itens) · inputs_sha256.json
src/         erprofiles: dados, modelos, estatística, validação cruzada, triagem, estilo visual
analysis/    s01 partição → s02 modelos nulos → s03 misturas → s04 estabilidade → s05 sofrimento
             → s06 validação cruzada → s07 triagem → s08 detectabilidade → s09 figuras → s10 modelo substituto
prepare/     gera o arquivo privado de tempos e dados sociodemográficos a partir da exportação do formulário
results/     JSON, tabelas, figuras e distribuições nulas agregados, com MANIFEST.sha256
```

## Reproduzir

```sh
python -m venv .venv && . .venv/bin/activate      # Python 3.12
pip install -r requirements.txt

python reproduce.py verify      # qualquer pessoa: confere cada resultado e recalcula os valores-p
python reproduce.py figures     # qualquer pessoa: redesenha as figuras a partir de results/
```

Refazer as análises exige os arquivos individuais, que ficam com a equipe de
pesquisa (ver [Dados e privacidade](#dados-e-privacidade)). Com acesso:

```sh
python reproduce.py run --data CAMINHO_DA_PASTA_PRIVADA --jobs 4          # cerca de 30 min em 2 núcleos
python reproduce.py run --data CAMINHO_DA_PASTA_PRIVADA --quick           # teste rápido, cerca de 3 min
```

A execução só começa se cada entrada corresponder ao SHA-256 registrado em
`config/inputs_sha256.json`, e grava apenas resultados agregados.

## Métodos em resumo

| Etapa | Pergunta | Método |
|---|---|---|
| s01 | Como é a partição? | K-Means (k-means++, 10 inícios, semente 42) em 22 dimensões padronizadas da DERS-36, do ERQ e da LESS-II; índices internos; PCA |
| s02 | Há mais estrutura que um contínuo? | Silhueta contra 10 000 bases gaussianas e 10 000 de cópula gaussiana; quatro cenários de composição das variáveis |
| s03 | Um modelo de verossimilhança prefere duas classes? | Misturas gaussianas, K = 1–5, quatro estruturas de covariância, BIC |
| s04 | Quão estável é? | Bootstrap, metades aleatórias (com e sem padronização separada), sementes, cinco imputações múltiplas |
| s05 | Os perfis acompanham o sofrimento? | Mann–Whitney, faixas convencionais da DASS-21, regressões ajustadas, gênero e período de coleta |
| s06 | Os perfis acrescentam informação fora da amostra? | Validação cruzada 5 × 20, todo o ajuste dentro de cada partição, intervalos corrigidos de Nadeau–Bengio |
| s07 | Houve respostas descuidadas? | Velocidade, sequências iguais, distância de Mahalanobis, consistência entre pares e ímpares; reanálise |
| s08 | O que o delineamento conseguiria detectar? | Grupos latentes simulados com as marginais e correlações observadas, pelo procedimento completo |
| s10 | Quais itens definem a atribuição? | Floresta aleatória nos 74 itens (descritiva; circular por construção) |

## Dados e privacidade

Nenhum dado individual está neste repositório. As análises leem seis arquivos
mantidos pela equipe de pesquisa e um arquivo derivado com tempos de resposta e
dados sociodemográficos codificados, todos identificados por SHA-256. Resultados
e figuras são resumos de grupo; o gráfico de pontos acima é desenhado a partir de
contagens por intervalo. A coleta foi online, com consentimento livre e
esclarecido; a aprovação ética e a autorização para uso secundário constam do
artigo. Ver [SECURITY.md](SECURITY.md) para solicitar acesso.

## Versões

[CHANGELOG.md](CHANGELOG.md). A versão 1.0.0 é o código da monografia do MBA do autor
(ICMC, Universidade de São Paulo, 2026), publicada quando o repositório se chamava
`estratificacao-risco-kmeans`; ela continua no histórico do Git e no Zenodo. A versão 2.0.0
é o pacote de reprodução do artigo.

## Citação

Ver [CITATION.cff](CITATION.cff) ou o botão "Cite this repository" do GitHub.

## Licença

MIT, para o código. Os questionários pertencem a seus autores e não são
redistribuídos aqui.
