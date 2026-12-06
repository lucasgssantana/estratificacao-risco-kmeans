"""Controle independente da R5. Grava somente resultados agregados. Python + NumPy/pandas/SciPy/scikit-learn/threadpoolctl."""
import argparse
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.stats import spearmanr
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import adjusted_rand_score, roc_auc_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

DERS = ["NonAcceptance", "Goals", "Impulse", "Awareness", "Strategies", "Clarity"]
ERQ = ["supressao", "reavaliacao"]
LESS = ["less_" + str(i) for i in range(1, 29)]
REVERTER = ["less_" + str(i) for i in (4, 6, 14, 15, 19, 24, 25, 26)]
DASS = {"depressao": ([3, 5, 10, 13, 16, 17, 21], 14),
        "ansiedade": ([2, 4, 7, 9, 15, 19, 20], 10),
        "estresse": ([1, 6, 8, 11, 12, 14, 18], 19)}
NREP = 20
NFOLDS = 5
B = 2000
SEED_IC = 20261125


def as_c(x):
    return np.ascontiguousarray(x, dtype=np.float64)


def km(x, k):
    return KMeans(n_clusters=k, n_init=10, random_state=42,
                  init="k-means++", max_iter=300, algorithm="lloyd").fit(as_c(x))


def hash_bytes(data):
    return hashlib.sha256(data).hexdigest()


def descritiva(dim, anon):
    d = dim[DERS].sum(axis=1).to_numpy()
    x = as_c(StandardScaler().fit_transform(dim.to_numpy()))
    c = PCA(n_components=1, svd_solver="full").fit_transform(x).ravel()
    c *= np.sign(spearmanr(c, d).statistic)
    rotulos = anon["perfil_k2_ref"].to_numpy()
    alto = max(np.unique(rotulos), key=lambda v: d[rotulos == v].mean())
    topo_k = rotulos == alto
    h = int(topo_k.sum())
    med = c >= np.median(c)
    ordenado = np.sort(c)
    if ordenado[-h] <= ordenado[-h-1]:
        raise ValueError("Empate na fronteira do corte por proporção")
    topo_cp1 = c >= (ordenado[-h] + ordenado[-h-1]) / 2
    ref = {k: km(x, k).labels_ for k in [2, 3]}
    if adjusted_rand_score(ref[2], rotulos) != 1.0:
        raise ValueError("Ajuste K2 principal e referência depositada divergentes")

    menos = anon[LESS].copy()
    if not np.isin(menos.to_numpy(), np.arange(1, 7)).all():
        raise ValueError("Faixa ou ausência nos itens brutos LESS-II")
    menos[REVERTER] = 7 - menos[REVERTER]
    total = menos.sum(axis=1).to_numpy()
    sub = [c for c in dim.columns if c not in DERS + ERQ]
    if len(sub) != 14 or not np.allclose(2*dim[sub].sum(axis=1), total, rtol=0, atol=1e-12):
        raise ValueError("As duas rotas de escoragem e alinhamento do total LESS-28 divergem")
    nove = dim[DERS + ERQ].copy()
    nove["LESS28"] = total
    multiplicadores = np.array([1]*6 + [4, 6, 1])
    somas = nove.to_numpy() * multiplicadores
    if not np.allclose(somas, np.rint(somas), rtol=0, atol=1e-10):
        raise ValueError("Os escores convertidos em somas não são inteiros")
    inteiro = np.ascontiguousarray(np.rint(somas), dtype="<i4")
    sem_ordem = np.ascontiguousarray(sorted(map(tuple, inteiro)), dtype="<i4")
    z = as_c(StandardScaler().fit_transform(nove.to_numpy()))
    clusters = {}
    for k in (2, 3):
        rot = km(z, k).labels_
        classes = sorted(np.unique(rot), key=lambda v: d[rot == v].mean())
        clusters[k] = {"n_menor_ate_maior_DERS": [int(sum(rot == v)) for v in classes],
                       "silhueta": float(silhouette_score(z, rot)),
                       "ARI_vs_22D_reajustada": float(adjusted_rand_score(ref[k], rot))}
    grade = []
    for cov in ("spherical", "diag", "tied", "full"):
        for k in range(1, 6):
            g = GaussianMixture(n_components=k, covariance_type=cov, n_init=5,
                                init_params="kmeans", random_state=42, reg_covar=1e-4,
                                tol=1e-3, max_iter=100).fit(z)
            tamanhos = np.bincount(g.predict(z), minlength=k)
            grade.append({"cov": cov, "K": k, "BIC": float(g.bic(z)),
                          "menor_n": int(tamanhos.min()), "convergiu": bool(g.converged_)})
    return {"rho_CP1_DERS": float(spearmanr(c, d).statistic),
            "CP1_mediana": [int((med == topo_k).sum()), float(adjusted_rand_score(med, topo_k))],
            "CP1_top103": [int((topo_cp1 == topo_k).sum()), float(adjusted_rand_score(topo_cp1, topo_k))],
            "colunas_9D": list(nove.columns), "sha256_somas_9D_ordenadas": hash_bytes(inteiro.tobytes()),
            "sha256_somas_9D_sem_ordem": hash_bytes(sem_ordem.tobytes()), "LESS28_9D": clusters,
            "grade_BIC_9D": grade, "vencedor": min(grade, key=lambda g: g["BIC"])}


def pesos_pareados(n):
    # Um vetor de multiplicidades por amostra bootstrap. O mesmo vetor cobre todos os folds e os dois modelos.
    indices = np.random.default_rng(SEED_IC).integers(0, n, size=(B, n))
    return np.vstack([np.bincount(i, minlength=n) for i in indices])


def pares_auc(prob, y):
    delta = prob[y == 1][:, None] - prob[y == 0][None, :]
    return (delta > 0).astype(float) + 0.5*(delta == 0)


def CV_contraste(x, ders, y, limiar, pesos):
    n = len(y)
    binario = (y >= limiar).astype(int)
    zfold = np.zeros((NREP, n, 2))
    media_auc = np.zeros(2)
    resumos_folds = []
    boot_auc = np.zeros(len(pesos))
    completos = np.ones(len(pesos), dtype=bool)
    digest = hashlib.sha256()
    for r in range(NREP):
        teste_por_pessoa = np.zeros(n, dtype=int)
        folds = StratifiedKFold(n_splits=NFOLDS, shuffle=True, random_state=42 + r)
        for numero_fold, (tr, te) in enumerate(folds.split(x, binario)):
            teste_por_pessoa[te] += 1
            digest.update(np.asarray(te, dtype="<i4").tobytes())
            pad = StandardScaler().fit(x[tr])
            xt, xv = as_c(pad.transform(x[tr])), as_c(pad.transform(x[te]))
            m = km(xt, 2)
            alto = max(np.unique(m.labels_), key=lambda v: ders[tr][m.labels_ == v].mean())
            ht = (m.labels_ == alto).astype(float)
            hv = (m.predict(xv) == alto).astype(float)
            yt = binario[te]
            probabilidades = []
            aucs = []
            for j, (ft, fv) in enumerate([
                (ders[tr, None], ders[te, None]),
                (np.column_stack([ders[tr], ht]), np.column_stack([ders[te], hv]))
            ]):
                p = StandardScaler().fit(ft)
                ft, fv = p.transform(ft), p.transform(fv)
                zfold[r, te, j] = LinearRegression().fit(ft, y[tr]).predict(fv)
                modelo = LogisticRegression(solver="lbfgs", C=1.0, max_iter=1000)
                pr = modelo.fit(ft, binario[tr]).predict_proba(fv)[:, 1]
                probabilidades.append(pr)
                auc_do_fold = float(roc_auc_score(yt, pr))
                aucs.append(auc_do_fold)
                media_auc[j] += auc_do_fold
            resumos_folds.append({"repeticao": r, "fold": numero_fold, "n_teste": len(te),
                                  "eventos_teste": int(yt.sum()), "n_superior_treino": int(ht.sum()),
                                  "n_superior_teste": int(hv.sum()), "AUC_M1_M4": aucs,
                                  "SSE_M1_M4": ((zfold[r, te, :] - y[te, None])**2).sum(axis=0).tolist()})
            # Diferença pareada de AUC pelo número ponderado de pares concordantes, com meio ponto por empate.
            a = pares_auc(probabilidades[1], yt) - pares_auc(probabilidades[0], yt)
            wp, wn = pesos[:, te[yt == 1]], pesos[:, te[yt == 0]]
            den = wp.sum(axis=1)*wn.sum(axis=1)
            ok = den > 0
            bfold = np.zeros(len(pesos))
            num = ((wp @ a) * wn).sum(axis=1)
            bfold[ok] = num[ok] / den[ok]
            # Comparação com implementação funcional independente para uma amostra bootstrap.
            if r == 0 and ok[0]:
                aval = [roc_auc_score(yt, pr, sample_weight=pesos[0,te]) for pr in probabilidades]
                if abs(bfold[0] - (aval[1]-aval[0])) > 1e-12:
                    raise ValueError("Diferença de AUC ponderada inconsistente")
            completos &= ok
            boot_auc += bfold
        if not np.all(teste_por_pessoa == 1):
            raise ValueError("Participante repetido ou ausente no teste da repetição")
    media_auc /= NREP*NFOLDS
    boot_auc = boot_auc[completos] / (NREP*NFOLDS)
    sq = ((zfold - y[None, :, None])**2).mean(axis=0)
    den = np.sum((y-y.mean())**2)
    r2 = 1-sq.sum(axis=0)/den
    den_b = pesos @ (y*y) - (pesos @ y)**2/pesos.sum(axis=1)
    ic_r = (pesos[den_b > 0] @ (sq[:,0]-sq[:,1]))/den_b[den_b > 0]
    return {"n": n, "n_eventos": int(binario.sum()), "sha256_indices_teste": digest.hexdigest(),
            "AUC_M1_M4": media_auc.tolist(), "R2_M1_M4": r2.tolist(), "por_fold": resumos_folds,
            "delta_AUC": float(np.diff(media_auc)[0]), "delta_R2": float(np.diff(r2)[0]),
            "IC95_deltaAUC": np.quantile(boot_auc, [.025,.975]).tolist(),
            "IC95_deltaR2": np.quantile(ic_r, [.025,.975]).tolist(), "B_efetivo_AUC": int(completos.sum())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for nome in ("dimensoes", "anonima", "escores", "saida"):
        parser.add_argument("--"+nome, type=Path, required=True)
    args = parser.parse_args()
    if args.saida.resolve() in {p.resolve() for p in (args.dimensoes, args.anonima, args.escores)}:
        parser.error("Selecione um caminho de saída diferente dos arquivos de entrada.")
    dim, anon, scored = [pd.read_csv(p) for p in (args.dimensoes, args.anonima, args.escores)]
    if dim.shape != (238,22) or len(anon) != 238 or len(scored) != 238:
        raise ValueError("Conferir as entradas dos 238 casos completos")
    if not np.allclose(scored[dim.columns], dim, atol=1e-12, rtol=0):
        raise ValueError("A ordem ou os escores das matrizes divergem")
    resultado = {"ambiente": {"Python": platform.python_version(), "sklearn": sklearn.__version__,
                              "NumPy": np.__version__, "SciPy": scipy.__version__, "pandas": pd.__version__},
                 "entradas_sha256": {k:hash_bytes(getattr(args,k).read_bytes())
                                      for k in ("dimensoes","anonima","escores")}}
    with threadpool_limits(1):
        resultado.update(descritiva(dim, anon))
        pesos = pesos_pareados(len(dim))
        resultado["contrastes"] = {}
        for nome, (itens, corte) in DASS.items():
            y = 2*anon[["dass_"+str(i) for i in itens]].sum(axis=1).to_numpy(dtype=float)
            if not np.allclose(y, scored[nome].to_numpy(), rtol=0, atol=1e-12):
                raise ValueError("A DASS reconstruída diverge para "+nome)
            resultado["contrastes"][nome] = CV_contraste(
                as_c(dim.to_numpy()), dim[DERS].sum(axis=1).to_numpy(), y, corte, pesos)
    args.saida.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.saida.with_suffix(args.saida.suffix+".tmp")
    tmp.write_text(json.dumps(resultado, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    tmp.replace(args.saida)
    print(args.saida)


if __name__ == "__main__":
    main()
