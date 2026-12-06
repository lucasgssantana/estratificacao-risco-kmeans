"""Atrito, demografia, contrastes DASS e medidas ordinais de S1 e S3. Somente agregados."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize_scalar
from scipy.special import ndtri
from reproduzir_mice_e_ordem import historical_table,numeric
from artigo import adjusted

ROOT=Path(__file__).resolve().parents[1]

def policorica(x,y):
    # Estimativa em dois estágios com limiares das marginais empíricas.
    freq=pd.crosstab(x,y).to_numpy()
    px=np.r_[0,np.cumsum(freq.sum(axis=1))/freq.sum()]
    py=np.r_[0,np.cumsum(freq.sum(axis=0))/freq.sum()]
    tx,ty=np.meshgrid(ndtri(px[1:-1]),ndtri(py[1:-1]),indexing="ij")
    nodes,weights=np.polynomial.legendre.leggauss(48)
    def objetivo(r):
        t=(nodes+1)*r/2
        dens=np.exp(-(tx[:,:,None]**2-2*tx[:,:,None]*ty[:,:,None]*t+ty[:,:,None]**2)/(2*(1-t*t)))/(2*np.pi*np.sqrt(1-t*t))
        cdf=np.outer(px,py)
        cdf[1:-1,1:-1]+=r/2*(dens@weights)
        prob=np.diff(np.diff(cdf,axis=0),axis=1)
        return -np.sum(freq*np.log(np.clip(prob,1e-300,1)))
    fit=minimize_scalar(objetivo,bounds=(-.99,.99),method="bounded",options={"xatol":1e-9})
    if not fit.success: raise ValueError("Ajuste policórico não convergiu.")
    return float(fit.x)

def analisar(p):
    a=pd.read_csv(p/"BASE_ANONIMIZADA_n238_v2_faixas.csv")
    s=pd.read_csv(p/"scored_238.csv");dim=pd.read_csv(p/"D22_scored.csv")
    h,_=historical_table(p/"BANCO_DE_DADOS_REFORMADO.csv");usp,_=historical_table(p/"USP.CSV")
    ex=usp.loc[~usp.index.isin(h.index)].copy()
    keys=json.loads((ROOT/"evidencias/chaves.json").read_text(encoding="utf8"))
    draw=ex[[f"ders_{i}" for i in range(1,37)]].apply(numeric)
    cols=[f"ders_{i}" for i in keys["DERS_REV"]];draw[cols]=6-draw[cols]
    reav=ex[[f"eqr_{i}" for i in keys["EQR_MAP"]["reavaliacao"]]].apply(numeric)
    ex_gender=numeric(ex.genero);valid_ex=ex_gender[ex_gender.isin([0,1])]
    tab=np.array([[sum(valid_ex==j) for j in [0,1]],[sum(s.genero==j) for j in [0,1]]])
    atrito={}
    for k,extra,full in [("idade",numeric(ex.idade),s.idade),("DERS",draw.sum(axis=1,min_count=36),dim[list(keys["DERS_MAP"])].sum(axis=1)),
                         ("reavaliacao",reav.mean(axis=1,skipna=False),dim.reavaliacao)]:
        v=extra.dropna();stat=stats.mannwhitneyu(v,full,alternative="two-sided")
        atrito[k]={"n":len(v),"M_extra":float(v.mean()),"M_full":float(full.mean()),"p":float(stat.pvalue)}
    demo={}
    for k in [2,3]:
        lab=a[f"perfil_k{k}_ref"];gr=[s[lab==i] for i in range(k)]
        conting=[[sum(t.genero==j) for j in (0,1)] for t in gr]
        chi,pval,*_=stats.chi2_contingency(conting,correction=False)
        pv=stats.mannwhitneyu(*[x.idade for x in gr]).pvalue if k==2 else stats.kruskal(*[x.idade for x in gr]).pvalue
        demo[str(k)]={"contagens_genero":conting,"p_genero":float(pval),"chi2":float(chi),"V":float(np.sqrt(chi/len(s))),
                      "p_idade":float(pv),"medianas_idade":[float(x.idade.median()) for x in gr]}
    pares={}
    for key in ["depressao","ansiedade","estresse"]:
        block={}
        for i,j in [(0,1),(0,2),(1,2)]:
            block[f"{i}-{j}"]={"p":float(stats.mannwhitneyu(s.loc[a.perfil_k3_ref==i,key],s.loc[a.perfil_k3_ref==j,key]).pvalue)}
        adjusted(block);pares[key]=block
    pc=pd.read_csv(ROOT/"referencia/polychoric.csv",index_col=0)
    ordinal={};novos={}
    itens=a.copy()
    rev=[f"less_{i}" for i in keys["LESS_REV"]]; itens[rev]=7-itens[rev]
    for k,(i,j) in keys["LESS_MAP"].items():
        corr=float(pc.loc[f"less_{i}",f"less_{j}"]);ordinal[k]=2*corr/(1+corr)
        rho=policorica(itens[f"less_{i}"],itens[f"less_{j}"]);novos[k]=2*rho/(1+rho)
    return {"n_exclusivos":len(ex),"atrito":atrito,"genero_exclusivos_0_1":tab[0].tolist(),
            "genero_exclusivos_2":int((ex_gender==2).sum()),"genero_exclusivos_ausente":int(ex_gender.isna().sum()),
            "p_fisher_genero":float(stats.fisher_exact(tab).pvalue),"demografia":demo,"pares_K3_DASS":pares,
            "idade":{"M":float(s.idade.mean()),"DP":float(s.idade.std()),"mediana":float(s.idade.median()),
                     "limites":[int(s.idade.min()),int(s.idade.max())]},"ordinal_matriz_arquivada":ordinal,"ordinal_dos_itens":novos}

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--dados",type=Path,required=True);p.add_argument("--saida",type=Path,required=True)
    a=p.parse_args();a.saida.parent.mkdir(parents=True,exist_ok=True)
    a.saida.write_text(json.dumps(analisar(a.dados),indent=2,ensure_ascii=False,allow_nan=False),encoding="utf8")
