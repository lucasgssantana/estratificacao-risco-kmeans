"""Simulações dos nulos de silhueta. As saídas contêm apenas estatísticas por réplica."""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import ndtr
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
CENARIOS = ("principal", "C6a", "C6b", "C6c", "C6d")
FATORES = [[3,5,7,9,10,16,17,20,22], [14,21,23,26,28], [11,13,27], [2,18,19], [1,4,6,8,12,15,24,25]]
DERS = ["NonAcceptance","Goals","Impulse","Awareness","Strategies","Clarity"]
ERQ = ["supressao","reavaliacao"]

def matrizes(pasta):
    raw = pd.read_csv(pasta/"BASE_ANONIMIZADA_n238_v2_faixas.csv")
    dim = pd.read_csv(pasta/"D22_scored.csv")
    scored = pd.read_csv(pasta/"scored_238.csv")
    keys = json.loads((ROOT/"evidencias/chaves.json").read_text(encoding="utf8"))
    itens = raw.copy()
    for prefix, teto in [("DERS",5),("LESS",6)]:
        rev = [f"{prefix.lower()}_{i}" for i in keys[prefix+"_REV"]]
        itens[rev] = teto+1-itens[rev]
    alfas = {}
    for prefix in ("DERS","EQR","LESS"):
        for nome, numeros in keys[prefix+"_MAP"].items():
            v = itens[[f"{prefix.lower()}_{i}" for i in numeros]]
            k = v.shape[1]
            alfas[nome] = k/(k-1)*(1-v.var(ddof=1).sum()/v.sum(axis=1).var(ddof=1))
    fatores = pd.DataFrame(index=dim.index)
    for j, grupo in enumerate(FATORES,1):
        bloco = raw[[f"less_{i}" for i in grupo]].copy()
        if j==5:
            for col in ["less_1","less_8","less_12"]:
                bloco[col] = 7-bloco[col]
        fatores[f"F{j}"] = bloco.mean(axis=1)
    np.testing.assert_allclose(fatores,scored[fatores.columns],atol=1e-12,rtol=0)
    c6a = dim[[c for c in dim if alfas[c]>=.50]]
    if c6a.shape[1]!=16:
        raise ValueError("A seleção pelo alfa bruto não reproduziu as 16 dimensões.")
    return {"principal":dim,"C6a":c6a,"C6b":pd.concat([dim[ERQ+DERS],fatores],axis=1),
            "C6c":dim[ERQ+DERS],"C6d":dim.drop(columns="duracao")}

def silhuetas(z):
    return [float(silhouette_score(z,KMeans(n_clusters=k,n_init=10,init="k-means++",random_state=42,
                    algorithm="lloyd",max_iter=300).fit_predict(z))) for k in (2,3)]

def parametros(frame):
    x = frame.to_numpy()
    z = StandardScaler().fit_transform(x)
    rho = stats.spearmanr(z).statistic
    return z.mean(axis=0),np.cov(z.T),np.linalg.cholesky(2*np.sin(np.pi*rho/6)+1e-9*np.eye(x.shape[1])),np.sort(x,axis=0)

def copula(rng,chol,ordenada):
    n,p = ordenada.shape
    u = ndtr(rng.standard_normal((n,p)) @ chol.T)
    # Interpolação linear das marginais empíricas, equivalente a quantile(method="linear").
    h = u*(n-1)
    lo = h.astype(int)
    hi = np.minimum(lo+1,n-1)
    col = np.arange(p)
    a,b = ordenada[lo,col],ordenada[hi,col]
    t = h-lo
    marginal = np.where(t>=.5,b-(b-a)*(1-t),a+(b-a)*t)
    return StandardScaler().fit_transform(marginal)

def lote(args):
    nome,start,stop,frame=args
    with threadpool_limits(1):
        mu,cov,chol,sort = parametros(frame)
        if nome=="principal":
            rng=np.random.default_rng(20261118+start)
        dados=[]
        for replica in range(start,stop):
            if nome=="principal":
                zg=StandardScaler().fit_transform(rng.multivariate_normal(mu,cov,len(frame)))
                zc=copula(rng,chol,sort)
                vals=silhuetas(zg)+silhuetas(zc)
            else:
                sid=CENARIOS.index(nome)
                rng=np.random.default_rng(np.random.SeedSequence([20261118,sid,replica]))
                vals=silhuetas(copula(rng,chol,sort))
            dados.append(vals)
    return nome,start,np.asarray(dados)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dados",required=True,type=Path)
    p.add_argument("--saida",required=True,type=Path)
    p.add_argument("--familia",choices=["todas","principal","c6"],default="todas")
    p.add_argument("--replicas",type=int,default=10000)
    p.add_argument("--jobs",type=int,default=2)
    args=p.parse_args()
    if not 1<=args.replicas<=10000 or not 1<=args.jobs<=64:p.error("Número de réplicas ou processos fora da faixa.")
    args.saida.mkdir(parents=True,exist_ok=True)
    frames=matrizes(args.dados)
    names=CENARIOS if args.familia=="todas" else (("principal",) if args.familia=="principal" else CENARIOS[1:])
    summary={"B":args.replicas,"semente":20261118,"cenarios":{}}
    jobs=[]; results={}
    with threadpool_limits(1):
        for nome in names:
            frame=frames[nome]
            cols=["G2","G3","C2","C3"] if nome=="principal" else ["C2","C3"]
            summary["cenarios"][nome]={"dimensoes":list(frame),"observada":silhuetas(StandardScaler().fit_transform(frame)),"ordem_vetores":cols}
            results[nome]=np.empty((args.replicas,len(cols)))
            batch=1000 if nome=="principal" else 125
            for start in range(0,args.replicas,batch):
                jobs.append((nome,start,min(start+batch,args.replicas),frame))
    with ProcessPoolExecutor(max_workers=args.jobs) as ex:
        for nome,start,result in ex.map(lote,jobs):
            results[nome][start:start+len(result)]=result
    for nome,array in results.items():
        info=summary["cenarios"][nome];info["recontagem"]={}
        for j,code in enumerate(info["ordem_vetores"]):
            v=array[:,j]; b=int((v>=info["observada"][int(code[-1])-2]).sum())
            ic=stats.binomtest(b,len(v)).proportion_ci()
            info["recontagem"][code]={"b":b,"p":(b+1)/(len(v)+1),"P95":float(np.quantile(v,.95)),"IC95":[ic.low,ic.high]}
            np.save(args.saida/f"{nome}_{code}.npy",v,allow_pickle=False)
    (args.saida/"resumo.json").write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding="utf8")
    print(args.saida/"resumo.json")

if __name__=="__main__":
    main()
