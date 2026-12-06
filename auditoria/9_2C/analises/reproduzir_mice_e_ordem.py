"""Reproduz as cinco imputações e testa a ordem das linhas. Escreve apenas agregados em JSON.
Uso: python reproduzir_mice_e_ordem.py --help
Os cinco nomes padrão correspondem aos arquivos da pesquisa. Cada caminho pode ser informado separadamente.
"""
import argparse
import ast
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.cluster import KMeans
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.linear_model import BayesianRidge
from sklearn.metrics import (adjusted_rand_score, calinski_harabasz_score,
                             davies_bouldin_score, silhouette_score)
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


def read_keys(path):
    # Recupera apenas constantes literais. O pipeline completo não é executado.
    required = {'DERS_MAP', 'LESS_MAP', 'EQR_MAP', 'DERS_REV', 'LESS_REV', 'DIMS22'}
    if path.suffix.lower() == '.json':
        source = json.loads(path.read_text(encoding='utf8'))
        return {key: source[key] for key in required}
    keys = {}
    for statement in ast.parse(path.read_text(encoding='utf-8-sig')).body:
        if isinstance(statement, ast.Assign) and isinstance(statement.targets[0], ast.Name):
            name = statement.targets[0].id
            if name in required:
                keys[name] = ast.literal_eval(statement.value)
    if set(keys) != required:
        raise ValueError('Conferir chaves e nomes das dimensões no pipeline indicado.')
    return keys


def numeric(series):
    return pd.to_numeric(series.astype(str).str.strip().str.replace(',', '.', regex=False),
                         errors='coerce')


def historical_table(path):
    frame = pd.read_csv(path, sep=';', encoding='utf-8-sig', dtype=str)
    frame.columns = frame.columns.str.strip()
    n = len(frame)
    frame.index = numeric(frame['id_registro'])
    return frame.loc[frame.index.notna()], n


def score(items, keys):
    items = items.copy()
    for instrument, maximum in [('ders', 5), ('less', 6)]:
        for i in keys[instrument.upper() + '_REV']:
            col = f'{instrument}_{i}'
            items[col] = maximum + 1 - items[col]
    dims = {}
    for instrument in ['eqr', 'less', 'ders']:
        for name, indices in keys[instrument.upper() + '_MAP'].items():
            group = items[[f'{instrument}_{i}' for i in indices]]
            dims[name] = group.sum(axis=1) if instrument == 'ders' else group.mean(axis=1)
    return pd.DataFrame(dims)[keys['DIMS22']]


def labels(z, k):
    return KMeans(n_clusters=k, n_init=10, init='k-means++', algorithm='lloyd',
                  max_iter=300, random_state=42).fit_predict(z)


def audit(args):
    keys = read_keys(args.pipeline)
    items = [f'{inst}_{i}' for inst, n in [('ders', 36), ('eqr', 10), ('less', 28)]
             for i in range(1, n + 1)]
    all95 = items + [f'dass_{i}' for i in range(1, 22)]
    hist, n_lines = historical_table(args.reformado)
    usp, _ = historical_table(args.usp)
    valid = hist[numeric(hist.genero).isin([0, 1])][all95].apply(numeric)
    complete = valid.dropna()
    external_ids = sorted(set(usp.index) - set(hist.index))
    extra = usp.loc[external_ids, items].apply(numeric).dropna(how='all')
    pool = pd.concat([valid[items], extra])
    if not pool.index.is_unique:
        raise ValueError('Há registros duplicados na união das entradas selecionadas.')
    common = pool.index.get_indexer(complete.index)
    if (common < 0).any():
        raise ValueError('Faltam casos completos na entrada MICE.')
    anon = pd.read_csv(args.anonima)
    canonical_dims = pd.read_csv(args.d22)[keys['DIMS22']]
    calculated = score(anon[items], keys)
    if not np.allclose(calculated, canonical_dims, rtol=0, atol=1e-12):
        raise ValueError('Escores reconstruídos diferem da matriz D22 fornecida.')
    signatures = [tuple(row) for row in anon[all95].to_numpy()]
    lookup = {key: index for index, key in enumerate(signatures)}
    if len(lookup) != len(anon) or set(lookup) != {tuple(row) for row in complete.to_numpy()} or len(anon) != len(complete):
        raise ValueError('Vínculo um a um entre as duas ordens dos 95 itens não demonstrado.')
    historical_order = np.array([lookup[tuple(row)] for row in complete.to_numpy()])
    historical_z = StandardScaler().fit_transform(score(complete[items], keys))
    reference = {k: labels(historical_z, k) for k in (2, 3)}
    lower = np.ones(len(items))
    upper = np.array([5] * 36 + [7] * 10 + [6] * 28)
    draws = []
    for seed in range(5):
        imputer = IterativeImputer(estimator=BayesianRidge(), sample_posterior=True,
                                   max_iter=10, min_value=lower, max_value=upper,
                                   initial_strategy='mean', random_state=seed)
        completed = pd.DataFrame(imputer.fit_transform(pool.to_numpy()), columns=items)
        z = StandardScaler().fit_transform(score(completed, keys))
        draws.append({'semente_imputacao': seed, **{
            f'K{k}': float(adjusted_rand_score(reference[k], labels(z, k)[common]))
            for k in (2, 3)}})
    means = {}
    for k in (2, 3):
        a = [r[f'K{k}'] for r in draws]
        means[f'K{k}'] = dict(media=float(np.mean(a)), dp_amostral=float(np.std(a, ddof=1)),
                               minimo=min(a), maximo=max(a))
    z = np.ascontiguousarray(StandardScaler().fit_transform(canonical_dims))
    ders_dims = [canonical_dims.columns.get_loc(col) for col in keys['DERS_MAP']]
    tests = []
    for name, order in [('anonimizada', np.arange(len(z))), ('historica', historical_order)]:
        x = np.ascontiguousarray(z[order])
        for k in (2, 3, 4):
            lab = labels(x, k)
            counts = sorted(np.unique(lab), key=lambda group: x[lab == group][:, ders_dims].mean())
            row = dict(ordem=name, K=k, tamanhos_ordenados_DERS=[int((lab == j).sum()) for j in counts],
                       silhueta=float(silhouette_score(x, lab)),
                       CH=float(calinski_harabasz_score(x, lab)), DB=float(davies_bouldin_score(x, lab)))
            if k in (2, 3):
                row['ARI_vs_depositada'] = float(adjusted_rand_score(anon[f'perfil_k{k}_ref'].to_numpy()[order], lab))
            tests.append(row)
    return dict(ambiente=dict(python=platform.python_version(), numpy=np.__version__,
                              pandas=pd.__version__, scipy=scipy.__version__, scikit_learn=sklearn.__version__),
                entradas_SHA256={f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in vars(args).values()},
                fluxo=dict(linhas_reformado=n_lines, uniao_ids=len(set(hist.index) | set(usp.index)),
                           historicos=len(hist), historicos_validos=len(valid), exclusivos_usp=len(external_ids),
                           exclusivos_elegiveis=len(extra), pool_MICE=len(pool), completos_comuns=len(complete)),
                parametros=dict(itens_imputados=74, DASS_na_imputacao=False, imputador='BayesianRidge',
                                iteracoes=10, posterior=True, sementes_imputacao=list(range(5)),
                                semente_kmeans=42, n_init_kmeans=10, arredondar_itens_imputados=False),
                MICE_por_imputacao=draws, MICE_resumo=means, teste_ordem=tests)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for flag, default in [('reformado', 'BANCO_DE_DADOS_REFORMADO.csv'), ('usp', 'USP.CSV'),
                          ('anonima', 'BASE_ANONIMIZADA_n238_v2_faixas.csv'),
                          ('pipeline', 'pipeline_final.py'), ('d22', 'D22_scored.csv')]:
        parser.add_argument('--' + flag, type=Path, default=Path(default), help=default)
    with threadpool_limits(limits=1):
        print(json.dumps(audit(parser.parse_args()), indent=2, ensure_ascii=False))
