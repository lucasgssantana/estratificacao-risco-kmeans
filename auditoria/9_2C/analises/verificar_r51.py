"""Conferência R5.1 do K-Means. Saída JSON agregada. Dados individuais ficam em memória."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import warnings

import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.stats import spearmanr
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import adjusted_rand_score, r2_score, roc_auc_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

DERS = ["NonAcceptance", "Goals", "Impulse", "Awareness", "Strategies", "Clarity"]
ERQ = ["supressao", "reavaliacao"]
LESS = [f"less_{k}" for k in range(1, 29)]
REVERSOS = [f"less_{k}" for k in (4, 6, 14, 15, 19, 24, 25, 26)]
DASS = {"depressao": ([3,5,10,13,16,17,21],14),
        "ansiedade": ([2,4,7,9,15,19,20],10), "estresse": ([1,6,8,11,12,14,18],19)}
MODELOS = ["M1","M2","M3","M4","M5"]
PARES = [("M4","M1"),("M3","M1"),("M3","M2"),("M3","M5")]
METRICAS = ["AUC","R2","RMSE"]

def digest(data):
    return hashlib.sha256(data).hexdigest()

def k2(x):
    return KMeans(n_clusters=2, n_init=10, random_state=42, init="k-means++",
                  algorithm="lloyd", max_iter=300).fit(np.ascontiguousarray(x))

def montar_9d(dimensoes, anon):
    itens = anon[LESS].copy()
    if not np.isin(itens, np.arange(1, 7)).all():
        raise ValueError("Conferir respostas LESS-II de 1 a 6")
    itens[REVERSOS] = 7-itens[REVERSOS]
    total = itens.sum(axis=1).to_numpy()
    pares = dimensoes.drop(columns=DERS+ERQ)
    if pares.shape[1] != 14 or not np.allclose(2*pares.sum(axis=1), total, rtol=0, atol=1e-12):
        raise ValueError("As duas rotas do total LESS-II divergem")
    nove = dimensoes[DERS+ERQ].copy()
    nove["LESS28"] = total
    assinavel = nove.to_numpy() * np.array([1]*6+[4,6,1])
    np.testing.assert_allclose(assinavel, np.rint(assinavel), rtol=0, atol=1e-10)
    assinatura = digest(np.asarray(np.rint(assinavel),dtype="<i4",order="C").tobytes())
    return np.ascontiguousarray(StandardScaler().fit_transform(nove.to_numpy())), assinatura

def comparar_limites(z):
    grade = []
    for cov in ("spherical","diag","tied","full"):
        for k in range(1,6):
            linha = {"cov":cov,"K":k}
            for teto in (100,200):
                with warnings.catch_warnings(record=True) as avisos:
                    warnings.simplefilter("always")
                    fit = GaussianMixture(n_components=k, covariance_type=cov, reg_covar=1e-4,
                        random_state=42, n_init=5, init_params="kmeans", tol=1e-3, max_iter=teto).fit(z)
                grupos = np.bincount(fit.predict(z),minlength=k)
                linha[str(teto)] = {"BIC":float(fit.bic(z)), "iteracoes_ajuste_retido":int(fit.n_iter_),
                    "convergiu":bool(fit.converged_), "menor_classe":int(grupos.min()),
                    "avisos": [w.category.__name__ for w in avisos]}
            grade.append(linha)
    resumo = {}
    for teto in ("100","200"):
        melhor = min(grade,key=lambda r:r[teto]["BIC"])
        resumo[teto] = {"cov":melhor["cov"],"K":melhor["K"],**melhor[teto]}
    return {"grade":grade,"minimos":resumo,
            "max_diferenca_BIC":max(abs(v["100"]["BIC"]-v["200"]["BIC"]) for v in grade),
            "max_iteracoes_do_ajuste_retido":max(v[t]["iteracoes_ajuste_retido"] for v in grade for t in ("100","200"))}

def preditores(x,ders,tr,te):
    z = StandardScaler().fit(x[tr])
    ztr = np.ascontiguousarray(z.transform(x[tr]))
    zte = np.ascontiguousarray(z.transform(x[te]))
    pca = PCA(n_components=1,svd_solver="full")
    ctr = pca.fit_transform(ztr).ravel()
    sinal = np.sign(spearmanr(ctr,ders[tr]).statistic)
    if sinal == 0 or not np.isfinite(sinal):
        raise ValueError("Orientação do CP1 indefinida")
    ctr *= sinal
    cte = pca.transform(zte).ravel()*sinal
    clusters = k2(ztr)
    alto = max(np.unique(clusters.labels_), key=lambda k: ders[tr][clusters.labels_==k].mean())
    gtr = clusters.labels_ == alto
    gte = clusters.predict(zte) == alto
    mediana = np.median(ctr)
    ordenados = np.sort(ctr)
    h = int(gtr.sum())
    if not 0 < h < len(ctr) or ordenados[-h] <= ordenados[-h-1]:
        raise ValueError("Fronteira de treino do corte por proporção inválida")
    corte_proporcao = (ordenados[-h]+ordenados[-h-1])/2
    return {
        "M1":(ders[tr,None],ders[te,None]), "M2":(ctr[:,None],cte[:,None]),
        "M3":(gtr[:,None],gte[:,None]), "M4":(np.column_stack((ders[tr],gtr)),np.column_stack((ders[te],gte))),
        "M5":((ctr >= mediana)[:,None],(cte >= mediana)[:,None])
    }, gte, cte >= corte_proporcao

def equivalencia_indices_pesos(y,binario,pontos,prob,fold_de):
    # Dez reamostragens de pessoas na primeira repetição. Teste de equivalência algébrica, sem estimar novos ICs.
    n = len(y)
    amostras = np.random.default_rng(20261125).integers(0,n,size=(10,n))
    erro = {"delta_R2":0.0,"delta_AUC":0.0}
    descartadas = 0
    for ids in amostras:
        w = np.bincount(ids,minlength=n)
        a = [r2_score(y[ids],pontos[ids,j]) for j in (0,3)]
        b = [r2_score(y,pontos[:,j],sample_weight=w) for j in (0,3)]
        erro["delta_R2"] = max(erro["delta_R2"],abs((a[1]-a[0])-(b[1]-b[0])))
        ind, pes = [], []
        for k in range(5):
            te = np.flatnonzero(fold_de == k)
            duplicado = ids[fold_de[ids] == k]
            if len(np.unique(binario[duplicado])) != 2:
                descartadas += 1
                break
            a = [roc_auc_score(binario[duplicado],prob[duplicado,j]) for j in (0,3)]
            b = [roc_auc_score(binario[te],prob[te,j],sample_weight=w[te]) for j in (0,3)]
            ind.append(a[1]-a[0])
            pes.append(b[1]-b[0])
        if len(ind) == 5:
            erro["delta_AUC"] = max(erro["delta_AUC"],abs(np.mean(ind)-np.mean(pes)))
    return {"n_replicas":len(amostras),"replicas_AUC_indefinida":descartadas,"maior_diferenca":erro}

def cruzada(x,ders,y,corte):
    n = len(y)
    binario = (y >= corte).astype(int)
    sha = hashlib.sha256()
    resultados = []
    acordos = []
    bootstrap = None
    for r in range(20):
        splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=42+r)
        valores = np.full((n,5),np.nan)
        probabilidades = np.full_like(valores,np.nan)
        atribuicoes = np.zeros((n,2),dtype=bool)
        fold_de = np.full(n,-1,dtype=int)
        for k,(tr,te) in enumerate(splitter.split(x,binario)):
            if np.any(fold_de[te] != -1) or np.intersect1d(tr,te).size:
                raise ValueError("Separação de treino e teste inválida")
            fold_de[te] = k
            sha.update(np.asarray(te,dtype="<i4").tobytes())
            especificacoes, grupo, acima = preditores(x,ders,tr,te)
            atribuicoes[te] = np.column_stack((grupo,acima))
            for j,m in enumerate(MODELOS):
                treino,teste = especificacoes[m]
                scaler = StandardScaler().fit(treino)
                treino,teste = scaler.transform(treino),scaler.transform(teste)
                valores[te,j] = LinearRegression().fit(treino,y[tr]).predict(teste)
                logistica = LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000).fit(treino,binario[tr])
                probabilidades[te,j] = logistica.predict_proba(teste)[:,1]
        if np.any(fold_de < 0) or not np.isfinite(valores).all() or not np.isfinite(probabilidades).all():
            raise ValueError("Previsão fora de treino incompleta")
        if not r:
            bootstrap = equivalencia_indices_pesos(y,binario,valores,probabilidades,fold_de)
        acordos.append({"n":int((atribuicoes[:,0]==atribuicoes[:,1]).sum()),
                        "ARI":float(adjusted_rand_score(*atribuicoes.T))})
        por_modelo = []
        for j in range(len(MODELOS)):
            auc = [roc_auc_score(binario[fold_de==k],probabilidades[fold_de==k,j]) for k in range(5)]
            por_modelo.append([float(np.mean(auc)),float(r2_score(y,valores[:,j])),
                               float(np.sqrt(np.mean((y-valores[:,j])**2)))])
        resultados.append(por_modelo)
    reps = np.asarray(resultados)
    medias = {m:dict(zip(METRICAS,reps[:,j,:].mean(axis=0).tolist())) for j,m in enumerate(MODELOS)}
    contrastes = {}
    for m,b in PARES:
        arr = reps[:,MODELOS.index(m),:]-reps[:,MODELOS.index(b),:]
        contrastes[m+"-"+b] = {nome:{"media":float(arr[:,j].mean()),"DP_entre_repeticoes":float(arr[:,j].std(ddof=1))}
                                for j,nome in enumerate(METRICAS)}
    return {"n":n,"eventos":int(binario.sum()),"sha256_indices_teste":sha.hexdigest(),"medias":medias,
            "contrastes":contrastes,"acordo_CP1_proporcao_K2_por_repeticao":acordos,
            "checagem_bootstrap":bootstrap}

def main():
    p = argparse.ArgumentParser(description=__doc__)
    for v in ("dimensoes","anonima","escores","saida"):
        p.add_argument("--"+v,required=True,type=Path)
    a = p.parse_args()
    ins = [a.dimensoes,a.anonima,a.escores]
    if a.saida.resolve() in [s.resolve() for s in ins]:
        p.error("Escolha uma saída distinta das entradas")
    dim,anon,scored = (pd.read_csv(s) for s in ins)
    if dim.shape != (238,22) or len(anon) != len(dim) or len(scored) != len(dim):
        raise ValueError("Conferir 238 participantes e 22 dimensões")
    np.testing.assert_allclose(dim,scored[dim.columns],rtol=0,atol=1e-12)
    x = np.ascontiguousarray(dim.to_numpy(),dtype=float)
    ders = dim[DERS].sum(axis=1).to_numpy()
    res = {"ambiente":{"Python":platform.python_version(), "sklearn":sklearn.__version__,
                        "numpy":np.__version__, "scipy":scipy.__version__, "pandas":pd.__version__},
           "fontes":{s.name:digest(s.read_bytes()) for s in ins}}
    with threadpool_limits(1):
        z,assinatura = montar_9d(dim,anon)
        res["SHA256_9D_ordem_anonimizada"] = assinatura
        rot = k2(z).labels_
        principal = k2(StandardScaler().fit_transform(x)).labels_
        if adjusted_rand_score(principal,anon["perfil_k2_ref"]) != 1.0:
            raise ValueError("Ajuste global K=2 em 22 dimensões diverge dos rótulos depositados")
        res["K2_9D"] = {"tamanhos_sem_ordem":sorted(np.bincount(rot).tolist()),
                       "silhueta":silhouette_score(z,rot),"ARI":adjusted_rand_score(principal,rot)}
        res["GMM"] = comparar_limites(z)
        res["CV"] = {}
        for nome,(itens,corte) in DASS.items():
            y = 2*anon[[f"dass_{i}" for i in itens]].sum(axis=1).to_numpy(dtype=float)
            np.testing.assert_allclose(y,scored[nome],rtol=0,atol=1e-12)
            res["CV"][nome] = cruzada(x,ders,y,corte)
    a.saida.parent.mkdir(parents=True,exist_ok=True)
    temp = a.saida.with_suffix(a.saida.suffix+".tmp")
    temp.write_text(json.dumps(res,indent=2,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf-8")
    temp.replace(a.saida)
    print(a.saida)

if __name__ == "__main__":
    main()
