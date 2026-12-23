"""Does the estimator used on the public US records (dm_value.py: net counts only, hours after each county's own peak against its peak and the outage
around it) give the true value of crews? Six simulated worlds with known truth (exploratory; the estimator was fixed on the US records before).

usage: python us_rule_sim.py
"""
import numpy as np, whatif as Q, whatif_confirm as C
from size_check import slope, pools
from concurrent.futures import ProcessPoolExecutor
BINS=[(0,.1),(.1,1),(1,3),(3,10),(10,1e3)]; MS=np.array([1.25,1.5,2.0]); L=lambda v: np.log(np.maximum(v,.01))
def world(w):
    Z=np.load(Q.OUT/f"data_{'base' if w=='base' else C.nm(w)}.npz"); Y=Z["Y"].astype(float); N,pool=Z["N"].astype(float),Z["pool"]; nt=len(Z["plan0"]); n=len(Y)-nt; W=Q.around(N,pool); T=Y.shape[-1]; H=np.arange(T)
    pk=Y.argmax(-1); top=Y.max(-1); B=np.einsum("ij,sjt->sit",W,Y); rows=[]
    for s in range(n):
        for i in np.flatnonzero(top[s]>=.01):
            k=pk[s,i]; tail=Y[s,i,k:]; e=np.flatnonzero(tail<.1*top[s,i]); e=e[0] if len(e) else len(tail); rows.append((s,i,k%24//3,100*top[s,i],100*B[s,i,k:k+max(e,1)].max(),tail[:max(e,1)].sum()/top[s,i],N[i]*tail[:max(e,1)].sum()))
    E=np.array(rows); w_=E[:,6]/E[:,6].sum(); eta=[];sh=[]
    for lo,hi in BINS:
        m=(E[:,4]>=lo)&(E[:,4]<hi)
        if m.sum()<80: eta.append(0.0); sh.append(w_[m].sum()); continue
        S=E[m]; D=np.c_[np.ones(m.sum()),L(S[:,3]),L(S[:,4]),(S[:,1][:,None]==np.arange(1,len(N))),(S[:,2][:,None]==np.arange(1,8))]; b=np.linalg.lstsq(D,np.log(S[:,5]),rcond=None)[0]; eta.append(b[1]+b[2]); sh.append(w_[m].sum())
    eta,sh=np.array(eta),np.array(sh); c=np.clip(eta,0,1); est=[100*float((sh*c).sum()*(1-1/m)) for m in MS]
    # truth for the hours after each county's own peak (or hour 12 if later), test storms
    t=np.arange(n,n+nt); k=np.maximum(pk[t],Q.H0); mask=H[None,None]>=k[...,None]; base=(Y[t]*mask).sum(-1)@N; tr=[100*(1-((Z[f"plan{i}"]*mask).sum(-1)@N).sum()/base.sum()) for i in range(3)]
    # pool totals after the pool's peak: hours against the stock at the peak, a storm counts by its hours
    P=np.stack([(Y*N[None,:,None])[:,pool==q].sum(1)/N[pool==q].sum() for q in range(4)],1); kp=P.argmax(-1); st=P.max(-1); aft=np.where(H[None,None]>=kp[...,None],P,0).sum(-1); NP=np.array([N[pool==q].sum() for q in range(4)]); ok=st[:n]>=.001; x,y=st[:n][ok],(aft[:n]*NP)[ok]; b=slope(x,y); ex=100*(1-MS**(1-b))
    # the same with the stock left at the peak as the size and the waiting share by size class
    f=lambda v:"/".join(f"{a:.0f}" for a in v); return f"{w:16s} true after the peak {f(tr):9s} | rule used on the US records {f(est):9s} elasticities {np.round(eta,2).tolist()} | exponent of pool hours on the peak {b:.2f}: {f(ex)}"
if __name__=="__main__":
    with ProcessPoolExecutor(3) as ex:
        for r in ex.map(world,list(Q.WORLDS)): print(r,flush=True)
