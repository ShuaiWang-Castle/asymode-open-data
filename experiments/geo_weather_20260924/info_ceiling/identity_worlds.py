"""The identity W(A, m) = m W(A / m, 1) without any forecaster: the same storms with 1/m of their faults, repaired again, against m times the crews, in
six worlds (diagnosis after the five-world confirmation did not pass).

usage: python identity_worlds.py
"""
import numpy as np, whatif as Q, jobsim as J
from concurrent.futures import ProcessPoolExecutor
MS=(1.25,1.5,2.0)
def world(a):
    w0,n=a; F=dict(np.load(J.BANK)); w=dict(Q.WORLDS[w0]); c=w.pop("c",J.CREWS); N,pool=J.region(np.random.default_rng(20261222)); K=J.crews(N,pool,c); cut=lambda o:o[:,Q.H0+1:Q.H0+Q.T+1].sum(); A=[]; k=0; I=len(N)
    while len(A)<n:
        s=J.storm(N,pool,F,np.random.default_rng([20261601,k])); k+=1; o=J.repair(s,N,pool,K,**w)["out"]
        if o[:,:Q.H0+1].max(1).sum()/N.sum()<.003: continue
        A.append([cut(o)]+[cut(J.repair(s,N,pool,K,m=m,**w)["out"]) for m in MS]+[cut(J.repair(s,N,pool,K,m=m,since=0,**w)["out"]) for m in MS]+[m*cut(J.repair(s,N,pool,K,harden=np.full(I,1-1/m),**w)["out"]) for m in MS])
    A=np.array(A); T=A.sum(0); return w0,100*(1-T[1:4]/T[0]),100*(1-T[4:7]/T[0]),100*(1-T[7:10]/T[0])
if __name__=="__main__":
    with ProcessPoolExecutor(3) as ex:
        for w,a,b,c in ex.map(world,[(w,60) for w in Q.WORLDS]): print(f"{w:18s} true, crews from hour 12: "+"/".join(f"{x:.1f}" for x in a)+" | true, crews from the start: "+"/".join(f"{x:.1f}" for x in b)+" | storm really shrunk and repaired again: "+"/".join(f"{x:.1f}" for x in c),flush=True)
