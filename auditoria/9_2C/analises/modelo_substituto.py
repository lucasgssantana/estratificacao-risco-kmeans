"""RF na ordem histórica. Valores Shapley de árvores, com probabilidades de caminho ponderadas."""
import argparse
from functools import lru_cache
from itertools import combinations
import json
from math import comb
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score,roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.tree import DecisionTreeClassifier
from reproduzir_mice_e_ordem import historical_table,numeric

@lru_cache(maxsize=None)
def quadratura(d):
    pts,weights=np.polynomial.legendre.leggauss((d+1)//2)
    return (pts+1)/2,weights/2

def shap_arvore(model,x,alvo):
    tree=model.tree_;out=np.zeros(x.shape);weight=tree.weighted_n_node_samples
    def visit(node,path):
        f=int(tree.feature[node])
        if f<0:
            vals=tree.value[node,0];vp=vals[alvo]/vals.sum()
            if not path or vp==0:return
            features=list(path)
            # Por folha, v(S) é um produto: indicador do ramo para variáveis presentes,
            # fração ponderada das amostras do nó para as demais. Combina splits repetidos.
            zeros=np.array([path[k][0] for k in features])
            ones=np.column_stack([path[k][1] for k in features])
            diff=ones-zeros
            # Integral Shapley de cada produto multilinear. Grau d-1, quadratura exata.
            val=np.zeros_like(diff)
            for t,w in zip(*quadratura(len(features))):
                prob=zeros+t*diff
                val+=w*np.prod(prob,axis=1)[:,None]/prob
            out[:,features]+=vp*diff*val
            return
        go_left=x[:,f]<=tree.threshold[node]
        for child,match in [(tree.children_left[node],go_left),(tree.children_right[node],~go_left)]:
            q,obs=path.get(f,(1.0,True))
            new=path.copy();new[f]=(q*weight[child]/weight[node],obs*match)
            visit(int(child),new)
    visit(0,{})
    return out

def teste_exato():
    rng=np.random.default_rng(23)
    x=rng.normal(size=(90,3)).astype("float32");y=(x[:,0]*x[:,1]+x[:,2]>0).astype(int)
    t=DecisionTreeClassifier(max_depth=5,random_state=42).fit(x,y)
    tr=t.tree_; rows=x[:7]
    def v(node,subset):
        f=tr.feature[node]
        if f<0:
            val=tr.value[node,0]
            return np.full(len(rows),val[1]/val.sum())
        l,r=tr.children_left[node],tr.children_right[node]
        vl,vr=v(l,subset),v(r,subset)
        if f in subset: return np.where(rows[:,f]<=tr.threshold[node],vl,vr)
        w=tr.weighted_n_node_samples
        return (w[l]*vl+w[r]*vr)/w[node]
    exact=np.zeros(rows.shape)
    for j in range(3):
        for k in range(3):
            for s in combinations([a for a in range(3) if a!=j],k):
                exact[:,j]+=(v(0,set(s)|{j})-v(0,set(s)))/(3*comb(2,k))
    np.testing.assert_allclose(exact,shap_arvore(t,rows,1),rtol=0,atol=1e-12)

def calcular(pasta):
    teste_exato()
    raw=pd.read_csv(pasta/"BASE_ANONIMIZADA_n238_v2_faixas.csv")
    hist,_=historical_table(pasta/"BANCO_DE_DADOS_REFORMADO.csv")
    itens=[f"{k}_{i}" for k,n in [("ders",36),("eqr",10),("less",28)] for i in range(1,n+1)]
    all95=itens+[f"dass_{i}" for i in range(1,22)]
    complete=hist.loc[numeric(hist.genero).isin([0,1]),all95].apply(numeric).dropna()
    keys={tuple(row):i for i,row in enumerate(raw[all95].to_numpy())}
    ordem=[keys[tuple(row)] for row in complete.to_numpy()]
    if len(set(ordem))!=238 or len(ordem)!=238:raise ValueError("A ordem histórica dos 238 casos não fechou.")
    x=raw[itens].iloc[ordem].to_numpy(dtype="float32");y=raw.perfil_k2_ref.iloc[ordem].to_numpy()
    def forest():return RandomForestClassifier(n_estimators=500,class_weight="balanced",random_state=42,n_jobs=1)
    prob=np.empty(len(y));acc=[];auc=[]
    for train,test in StratifiedKFold(5,shuffle=True,random_state=42).split(x,y):
        m=forest().fit(x[train],y[train]); prob[test]=m.predict_proba(x[test])[:,list(m.classes_).index(1)]
        acc.append(accuracy_score(y[test],m.predict(x[test]))); auc.append(roc_auc_score(y[test],prob[test]))
    m=forest().fit(x,y);c=list(m.classes_).index(1)
    contrib=np.zeros_like(x,dtype=float);baseline=0.
    for tree in m.estimators_:
        val=tree.tree_.value[0,0];baseline+=val[c]/val.sum()
        contrib+=shap_arvore(tree,x,c)
    contrib/=len(m.estimators_);baseline/=len(m.estimators_)
    model_prob=m.predict_proba(x)[:,c]
    err=float(np.max(np.abs(contrib.sum(axis=1)+baseline-model_prob)))
    if err>1e-9:raise ValueError("Aditividade SHAP incompatível com as probabilidades do RF")
    frame=pd.DataFrame({"item":itens,"Gini":m.feature_importances_,"SHAP_abs_medio":np.abs(contrib).mean(axis=0)})
    frame["pos_Gini"]=frame.Gini.rank(ascending=False,method="min").astype(int)
    frame["pos_SHAP"]=frame.SHAP_abs_medio.rank(ascending=False,method="min").astype(int)
    return {"classe":1,"ordem":"histórica vinculada pelos 95 itens","preditores":itens,"n":len(y),
            "acuracia_por_fold":acc,"acuracia_media":float(np.mean(acc)),"DP_folds":float(np.std(acc)),
            "AUC_OOF_agregada":float(roc_auc_score(y,prob)),"AUC_media_folds":float(np.mean(auc)),
            "AUC_reaplicacao_ajuste_integral":float(roc_auc_score(y,model_prob)),
            "SHAP_erro_max_aditividade":err,"SHAP_probabilidade_base":baseline,
            "ranking":frame.sort_values("pos_Gini").to_dict(orient="records")}

if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("--dados",type=Path,required=True);ap.add_argument("--saida",type=Path,required=True)
    a=ap.parse_args();a.saida.parent.mkdir(parents=True,exist_ok=True);a.saida.write_text(json.dumps(calcular(a.dados),indent=2,ensure_ascii=False,allow_nan=False),encoding="utf8")
