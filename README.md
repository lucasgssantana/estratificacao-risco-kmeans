# Perfis de regulação emocional por K-Means

Estudo transversal com 238 adultos. O agrupamento usa 22 dimensões de regulação emocional obtidas da DERS-36, do ERQ e da LESS-II. A DASS-21 fica fora da construção dos grupos e permite examinar sua associação com sintomas na mesma amostra. O projeto começou no MBA em Inteligência Artificial e Big Data do ICMC-USP.

## Resultados da edição 9.2C

A solução descritiva de dois grupos tem 135 e 103 participantes. Na análise principal, a silhueta de K = 2 supera o percentil 95 do nulo gaussiano e fica abaixo do percentil 95 do nulo de cópula. A interpretação depende da distribuição de referência. Isso é compatível com uma organização dimensional. Demonstrar a existência de um contínuo ou de categorias naturais exigiria evidência adicional.

| K | Nulo | Silhueta observada | Percentil 95 | Excedências em 10.000 | p de Monte Carlo |
| --- | --- | ---: | ---: | ---: | ---: |
| 2 | Gaussiano | 0,212 | 0,204 | 132 | 0,013 |
| 2 | Cópula | 0,212 | 0,219 | 1.455 | 0,146 |
| 3 | Gaussiano | 0,119 | 0,129 | 2.608 | 0,261 |
| 3 | Cópula | 0,119 | 0,134 | 5.277 | 0,528 |

Calcula-se p = (b + 1)/(B + 1), com b igual ao número de silhuetas simuladas maiores ou iguais à observada, antes do arredondamento. As tabelas descritivas de K = 3 usam a partição depositada de 91/87/60. Na ordem anonimizada, o reajuste produz 91/88/59, com uma atribuição diferente (ARI = 0,98848).

A composição das dimensões também importa. Nas novas simulações de cópula para K = 2, os valores de p foram 0,0210 (C6a), 0,0355 (C6b), 0,0120 (C6c) e 0,1569 (C6d). Nos três primeiros cenários, a silhueta ultrapassou o P95 em 0,0024 a 0,0110. Para K = 3, os quatro valores de p excederam 0,05. No cenário restrito à DERS e ao ERQ, o BIC selecionou K = 4, 3, 2 e 1 nas covariâncias esférica, diagonal, compartilhada e plena, respectivamente.

| Análise | Resultado reproduzido |
| --- | --- |
| Estabilidade entre metades | ARI mediano de 0,763 em K = 2 e 0,642 em K = 3 (200 divisões). |
| Imputação múltipla | Nas cinco imputações dos 263 elegíveis, ARI médio de 0,915 e 0,894 para K = 2 e 3, nos 238 casos comuns. |
| DASS-21 | Ao menos uma subescala na faixa moderada ou superior em 64/135 e 98/103 participantes, nos perfis de menor e maior desregulação. OR = 21,74 (IC95% de 8,33 a 56,79). |
| Modelo substituto | AUC de 0,992 nas probabilidades fora do treino e 1,000 na reaplicação do ajuste integral. O Random Forest tenta recuperar o rótulo de K-Means que deriva das mesmas respostas. |
| Comparação com DERS contínua | Acrescentar o perfil ao modelo da DERS elevou a AUC para depressão em 0,0196 (IC95% de 0,0077 a 0,0333). Os ICs de ΔR² incluíram zero nos três desfechos. |

## Verificar ou recalcular

A conferência numérica usou Python 3.12.16, NumPy 2.3.5, pandas 2.2.3, SciPy 1.17.0 e scikit-learn 1.8.0. A partir da raiz do repositório, use um ambiente Python 3.12 e execute os comandos abaixo.

```sh
python -m pip install -r auditoria/9_2C/requirements.txt
python auditoria/9_2C/reproduzir.py verificar
```

Com os arquivos desta versão, qualquer pessoa pode conferir as assinaturas SHA-256, recontar os 12 vetores de silhuetas simuladas e comparar os 20 BICs da análise principal com a tabela de referência. Os vetores contêm estatísticas de simulações. O pequeno exemplo em Excel do TCC tem cinco linhas de exemplo e não corresponde à amostra do artigo.

Para refazer as análises desde as respostas, o pesquisador autorizado deve reunir em uma pasta local as seis fontes listadas no manifesto de entradas. O programa valida seus nomes e assinaturas antes de iniciar. Recalcula 60.000 bases simuladas (120.000 ajustes de K-Means), a estabilidade, as misturas, as cinco imputações, as associações com a DASS-21, os controles R5/R5.1 e o modelo substituto. Compara sete saídas agregadas e os 12 vetores antes de gravar o resultado. [Manifesto das seis entradas](auditoria/9_2C/evidencias/fontes_privadas_sha256.json)

```sh
python auditoria/9_2C/reproduzir.py recalcular --dados "CAMINHO_DAS_SEIS_FONTES" --jobs 4
```

Os resultados ficam em `outputs/9_2C/`. A opção `--saida` permite indicar outra pasta nova. Os dados individuais permanecem sob acesso dos responsáveis pela pesquisa. [Registro da execução com as seis fontes](auditoria/9_2C/evidencias/conferencia_da_execucao.json)

## Alcance da reprodução

- Os quatro vetores da análise principal correspondem às distribuições arquivadas. Os oito vetores de C6 documentam a **nova execução**. As oito decisões a 5% coincidem com a tabela histórica. As contagens diferem e os vetores históricos de C6 permanecem indisponíveis. [Contagens históricas para comparação](auditoria/9_2C/referencia/sensibilidades_C6_arquivadas.csv)
- O novo ajuste de Random Forest gerou o ranking agregado dos 74 itens. A reprodução ponto a ponto da Figura 5 da rodada R4 depende do ajuste histórico. [Métricas e ranking do modelo reestimado](auditoria/9_2C/evidencias/rf.json)
- As análises históricas do TCC e do primeiro manuscrito continuam em `src/`. A rotina `src/pipeline_paper.py` usa 1.000 réplicas e a configuração antiga dos nulos. O BLRT pertence àquela investigação. O comando `recalcular` acima executa o protocolo da 9.2C.
