"""Reanálise dos resultados descritivos e inferenciais. Grava somente agregados."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score, calinski_harabasz_score, davies_bouldin_score, roc_auc_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from simular import DERS, matrizes

ROOT=Path(__file__).resolve().parents[1]
THRESHOLDS={"depressao":14,"ansiedade":10,"estresse":19}

def summary(x):
    return [float(np.mean(x)),float(np.std(x,ddof=1))]

def group_test(y,g):
    groups=[y[g==i] for i in np.unique(g)]
    result={"n":[len(x) for x in groups],"M_DP":[summary(x) for x in groups]}
    if len(groups)==2:
        u,p=stats.mannwhitneyu(groups[0],groups[1],alternative="two-sided")
        result.update(U=float(u),p=float(p),rrb=float(1-2*u/(len(groups[0])*len(groups[1]))))
    else:
        h,p=stats.kruskal(*groups);result.update(H=float(h),p=float(p))
    return result

def adjusted(rows):
    values=np.array([v["p"] for v in rows.values()]);order=np.argsort(values)
    holm=np.minimum(1,np.maximum.accumulate((len(values)-np.arange(len(values)))*values[order]))
    bh=stats.false_discovery_control(values)
    for i,v in enumerate(rows.values()):
        v.update(holm=float(holm[np.where(order==i)[0][0]]),BH=float(bh[i]))

def association(event,g):
    table=np.array([np.bincount(event[g==i].astype(int),minlength=2) for i in (0,1)])
    a,b=table[0];c,d=table[1]
    odds=float(d*a/(b*c)); se=np.sqrt((1/table).sum()); chi,p,*_=stats.chi2_contingency(table,correction=False)
    return {"positivos":[int(b),int(d)],"denominadores":table.sum(axis=1).tolist(),"p":float(p),
            "V":float(np.sqrt(chi/len(g))),"OR":odds,"IC95":np.exp(np.log(odds)+np.array([-1,1])*1.959963984540054*se).tolist()}

def ols(y,x):
    x=np.column_stack([np.ones(len(y)),x]); b=np.linalg.lstsq(x,y,rcond=None)[0]
    e=y-x@b; sse=e@e; sst=((y-y.mean())**2).sum(); df=len(y)-x.shape[1]
    se=np.sqrt(np.diag(np.linalg.inv(x.T@x))*(sse/df)); t=stats.t.ppf(.975,df)
    return {"coef":b.tolist(),"p":(2*stats.t.sf(abs(b/se),df)).tolist(),
            "IC95":np.array([b-t*se,b+t*se]).T.tolist(),"R2":float(1-sse/sst),
            "gl_res":df}

def incremental(y,ders,design,cut,cv=True):
    x=np.column_stack([ders,design]); a=ols(y,ders); b=ols(y,x); delta=b["R2"]-a["R2"]
    df=a["gl_res"]-b["gl_res"]; F=(delta/df)/((1-b["R2"])/b["gl_res"])
    res={"delta_R2":delta,"F":float(F),"p":float(stats.f.sf(F,df,b["gl_res"])),"gl1":df,"gl2":b["gl_res"]}
    if cv:
        out=[]
        event=(y>=cut).astype(int)
        for rep in range(20):
            for tr,te in StratifiedKFold(5,shuffle=True,random_state=42+rep).split(x,event):
                scores=[]
                for xx in (x[:,1:],x):
                    clf=LogisticRegression(max_iter=1000,random_state=42).fit(xx[tr],event[tr])
                    scores.append(roc_auc_score(event[te],clf.predict_proba(xx[te])[:,1]))
                out.append(scores)
        res["AUC_perfil"],res["AUC_combinada"]=np.mean(out,axis=0).tolist()
    return res

def main_grid(z,groups):
    result=[]
    for cov in ("spherical","diag","tied","full"):
        for k in range(1,6):
            m=GaussianMixture(n_components=k,covariance_type=cov,n_init=10,random_state=42,
                              max_iter=300,reg_covar=1e-6).fit(z)
            lab=m.predict(z)
            result.append({"cov":cov,"K":k,"BIC":float(m.bic(z)),"menor_n":int(min(np.bincount(lab,minlength=k))),
                           "ARI":float(adjusted_rand_score(groups[k],lab)) if k in groups else None,
                           "convergiu":bool(m.converged_)})
    return result

def fit_km(z,k,seed=42):
    return KMeans(n_clusters=k,n_init=10,random_state=seed,init="k-means++",algorithm="lloyd",max_iter=300).fit(z)

def estabilidade(z,labels):
    out={}
    n=len(z)
    for k,ref in labels.items():
        rng=np.random.RandomState(42); boots=[];between=[];official=[]
        for _ in range(100):
            boot=fit_km(z[rng.choice(n,n,replace=True)],k).predict(z)
            boots.append(adjusted_rand_score(ref,boot))
        rng=np.random.RandomState(42)
        for _ in range(200):
            a,b=np.array_split(rng.permutation(n),2)
            l1,l2=fit_km(z[a],k).predict(z),fit_km(z[b],k).predict(z)
            between.append(adjusted_rand_score(l1,l2));official.append(adjusted_rand_score(ref,l1))
        seeds=[adjusted_rand_score(ref,fit_km(z,k,ss).labels_) for ss in range(100)]
        out[str(k)]={key:{"mediana":float(np.median(v)),"min":float(np.min(v)),"max":float(np.max(v))}
                     for key,v in dict(bootstrap=boots,entre_metades=between,metade_vs_ref=official,sementes=seeds).items()}
    return out

def estudo(pasta):
    anon=pd.read_csv(pasta/"BASE_ANONIMIZADA_n238_v2_faixas.csv"); dim=pd.read_csv(pasta/"D22_scored.csv")
    scored=pd.read_csv(pasta/"scored_238.csv");z=np.load(pasta/"Z.npy",allow_pickle=False)
    keys=json.loads((ROOT/"evidencias/chaves.json").read_text(encoding="utf8"))
    np.testing.assert_allclose(StandardScaler().fit_transform(dim),z,atol=1e-12,rtol=0)
    labs={k:anon[f"perfil_k{k}_ref"].to_numpy() for k in (2,3)};g=labs[2]
    np.testing.assert_array_equal(labs[2],scored["L2"])
    ders=dim[DERS].sum(axis=1).to_numpy();age=scored.idade.to_numpy();gender=scored.genero.to_numpy()
    np.testing.assert_array_equal(gender,anon.genero)
    ycols={name:scored[name].to_numpy(dtype=float) for name in THRESHOLDS}
    for key,y in ycols.items():np.testing.assert_array_equal(y,anon[[f"dass_{i}" for i in keys["DASS_MAP"][key]]].sum(axis=1)*2)
    out={"n":len(dim),"tamanhos":{str(k):np.bincount(v).tolist() for k,v in labs.items()}}
    curve=[]
    for k in range(1,11):
        m=fit_km(z,k);row={"K":k,"inercia":float(m.inertia_)}
        if k>1:row.update(silhueta=float(silhouette_score(z,m.labels_)),CH=float(calinski_harabasz_score(z,m.labels_)),
                          DB=float(davies_bouldin_score(z,m.labels_)))
        curve.append(row)
    out["curva"]=curve;out["estabilidade"]=estabilidade(z,labs);out["BIC_22D"]=main_grid(z,{k:fit_km(z,k).labels_ for k in (2,3)})
    pca=PCA(svd_solver="full").fit(z); sc=pca.transform(z)[:,0]
    sc*=np.sign(stats.spearmanr(sc,ders).statistic)
    out["PCA"]={"variancia":pca.explained_variance_ratio_[:2].tolist(),"mediana_CP1":float(np.median(sc)),
                "contingencia_mediana":pd.crosstab(sc>=np.median(sc),g).to_numpy().tolist(),
                "centroides_z":{str(k):[z[lab==i].mean(axis=0).tolist() for i in np.unique(lab)] for k,lab in labs.items()}}
    out["dimensoes"]={}
    for k,lab in labs.items():
        measures={c:group_test(dim[c].to_numpy(),lab) for c in dim}
        adjusted(measures);out["dimensoes"][str(k)]=measures
    perfis_t7={}
    for k in (2,3):
        cent=pd.read_csv(ROOT/"evidencias"/f"centroids_k{k}.csv",index_col=0)[dim.columns].to_numpy()
        raw_labels=((z[:,None,:]-cent[None,:,:])**2).sum(axis=2).argmin(axis=1)
        order=np.argsort([ders[raw_labels==i].mean() for i in range(k)])
        perfis_t7[k]=np.argsort(order)[raw_labels]
    out["referencias_T7"]={str(k):{"n":np.bincount(l).tolist(),"concordantes_com_depositada":int((l==labs[k]).sum())} for k,l in perfis_t7.items()}
    out["DASS"]={};out["faixas"]={};out["incremental"]={};out["S7"]={}
    rng=np.random.default_rng(42);idx=rng.integers(0,len(g),size=(1000,len(g)))
    outcome_events=[]
    for key,y in ycols.items():
        cut=THRESHOLDS[key];outcome_events.append(y>=cut)
        out["DASS"][key]={str(k):group_test(y,lab) for k,lab in labs.items()}
        out["faixas"][key]=association(y>=cut,g)
        regs={str(k):incremental(y,ders,lab[:,None],cut) for k,lab in perfis_t7.items()}
        nom=(perfis_t7[3][:,None]==[1,2]).astype(float)
        regs["3_nominal"]=incremental(y,ders,nom,cut)
        binary=ders>=98
        regs["DERS98"]={"n_acima":int(binary.sum()),"AUC":float(roc_auc_score(y>=cut,binary))}
        out["incremental"][key]=regs
        design=np.column_stack([g,gender,age]);adj=ols(y,design);xx=np.column_stack([np.ones(len(y)),design])
        coefs=np.array([np.linalg.lstsq(xx[ids],y[ids],rcond=None)[0] for ids in idx])
        adj["bootstrap_perfil"]=np.quantile(coefs[:,1],[.025,.975]).tolist()
        out["S7"][key]={"OLS":adj,"estratos":{str(i):group_test(y[gender==i],g[gender==i]) for i in (0,1)}}
    out["faixas"]["uma_ou_mais"]=association(np.any(outcome_events,axis=0),g)
    out["faixas"]["tres"]=association(np.all(outcome_events,axis=0),g)
    out["alfa"]={}
    raw=anon.copy()
    for prefix,maximum in [("DERS",5),("LESS",6)]:
        cs=[f"{prefix.lower()}_{i}" for i in keys[prefix+"_REV"]]; raw[cs]=maximum+1-raw[cs]
    for prefix in ["DASS","EQR","DERS","LESS"]:
        for name,idxs in keys[prefix+"_MAP"].items():
            t=raw[[f"{prefix.lower()}_{i}" for i in idxs]]; p=len(idxs)
            out["alfa"][name]=float(p/(p-1)*(1-t.var().sum()/t.sum(axis=1).var()))
    out["C6"]={}
    ref={k:fit_km(z,k).labels_ for k in (2,3)}
    for name,frame in matrizes(pasta).items():
        if name=="principal":continue
        zs=StandardScaler().fit_transform(frame);rs={}
        for k in (2,3):
            lab=fit_km(zs,k).labels_;rs[str(k)]={"ARI":float(adjusted_rand_score(ref[k],lab)),"sil":float(silhouette_score(zs,lab))}
        best={}
        for cov in ("spherical","diag","tied","full"):
            bics=[GaussianMixture(k,covariance_type=cov,n_init=5,random_state=42,reg_covar=1e-4).fit(zs).bic(zs) for k in range(1,6)]
            best[cov]={"K":int(np.argmin(bics)+1),"BICs":list(map(float,bics))}
        out["C6"][name]={"variaveis":list(frame),"kmeans":rs,"GMM":best}
    return out

if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("--dados",type=Path,required=True);ap.add_argument("--saida",type=Path,required=True)
    args=ap.parse_args()
    with threadpool_limits(1):res=estudo(args.dados)
    args.saida.parent.mkdir(parents=True,exist_ok=True)
    args.saida.write_text(json.dumps(res,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf8")
