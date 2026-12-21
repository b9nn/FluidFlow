# Step 3. NN transfer curves with the a_LCA = 0.6 source NN (paper_methods.NNSourceFamily, 20,000-row subsample).
# Two kinds, same seeds 42-46, N values and test split as TransRF:
#   blend   the three-branch NN blend (paper_methods.optimized_transfer with the NN family). Not layer freezing.
#   freeze  Frozen NN: the source NN with its first k Linear layers frozen and the rest fine-tuned on the N target
#           rows (lr 3e-4, no weight decay, 200 epochs for N < 100 else 150). k = 0, 1, 2 of the 3 layers (k = 0
#           fine-tunes everything), outputs F0/SPL/ACFL/PC on both targets. Keys freeze{k}: the source's input/output
#           scalers; freeze{k}_tgt: scalers refit on the N target rows (lets the output layer start near the target range).
# Usage: python lca06_nn_transfer.py {TBCM_blend, BM_blend, TBCM_freeze, BM_freeze}
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import paths as PT
import sys,os,json,copy,warnings;warnings.filterwarnings('ignore');sys.dont_write_bytecode=True
import numpy as np,pandas as pd,torch,paper_methods as PM
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
torch.set_num_threads(3);SH=sys.argv[1]  # shard name: TBCM_freeze BM_freeze TBCM_blend BM_blend
F=['a_CT','a_TA','PS'];O4=['F0','SPL','ACFL','PC'];NS=[10,20,50,100,200,500]
src=pd.read_parquet(PT.BCM_SOURCE).rename(columns={'Ps':'PS'});src=src[np.isclose(src.a_LCA,.6)].reset_index(drop=True);assert len(src)==180471
bm=pd.read_csv(PT.BM_TARGET).rename(columns={'Ps':'PS'});bm=bm[bm.ACFL>30].dropna(subset=O4+['CPP']).reset_index(drop=True)
ja=pd.read_parquet(PT.TBCM_TARGET).rename(columns={'Ps':'PS'}).reset_index(drop=True);ja=ja[np.isclose(ja.a_LCA,.6)].reset_index(drop=True)
print('rows',len(src),len(bm),len(ja),flush=True)
S={}
def source(O):
    k=tuple(O)
    if k not in S:
        s=src.dropna(subset=O); S[k]=PM.NNSourceFamily().fit(s[F].values,s[O].values); print('source fit',k,flush=True)
    return S[k]
def parts(fit): # net and scalers captured by the fitted predictor
    f=fit._predict; return {n:c.cell_contents for n,c in zip(f.__code__.co_freevars,f.__closure__)}
def freeze(fit,X,Y,Xq,k,sc,sched):
    p=parts(fit);net=copy.deepcopy(p['net']);sx,sy=(p['sx'],p['sy']) if sc=='src' else (StandardScaler().fit(X),StandardScaler().fit(Y))
    L=[m for m in net if isinstance(m,nn.Linear)]
    for m in L[:k]:
        for q in m.parameters(): q.requires_grad=False
    lr,wd,ep=(3e-3,1e-4,800) if sched=='base' else (3e-4,0,200 if len(X)<100 else 150)
    opt=torch.optim.Adam([q for q in net.parameters() if q.requires_grad],lr=lr,weight_decay=wd);lf=nn.MSELoss()
    xt=torch.FloatTensor(sx.transform(X));yt=torch.FloatTensor(sy.transform(Y));net.train()
    for _ in range(ep): opt.zero_grad();lf(net(xt),yt).backward();opt.step()
    with torch.no_grad(): return sy.inverse_transform(net(torch.FloatTensor(sx.transform(Xq))).numpy())
res={}
def run(key,df,O,fn):
    kind='blend' if 'blend' in key else 'freeze'
    if SH!=key.split('|')[0]+'_'+kind: return
    res[key]={}
    for n in NS:
        a=[];b=[]
        for s in range(5):
            rs=42+s;tr=df.sample(n=n,random_state=rs);po=df.drop(tr.index);te=po.sample(n=min(1000,len(po)),random_state=rs)
            p=fn(tr[F].values,tr[O].values,te[F].values,rs)
            a.append([PM.r2(te[o].values,p[:,j]) for j,o in enumerate(O)]);b.append([PM.nrmse(te[o].values,p[:,j]) for j,o in enumerate(O)])
        res[key][n]={'outputs':O,'r2':np.mean(a,0).tolist(),'sd0':np.std(a,0).tolist(),'nrmse':np.mean(b,0).tolist(),'runs_r2':a}
    print(key,np.round(res[key][50]['r2'],4),flush=True);json.dump(res,open(os.path.join(PT.RESULTS,f'nn_lca06_{SH}.json'),'w'))
D=[('TBCM|JASA06_O4',ja,O4),('BM|O4',bm,O4)]
for nme,df,O in [('TBCM|JASA06_O4',ja,O4),('BM|O5',bm,O4+['CPP'])]:
    run(f'{nme}|blend',df,O,lambda X,Y,Q,rs:PM.optimized_transfer(PM.NNFamily(),X,Y,Q,source(O),seed=rs)[0])
for nme,df,O in D:
    for k in (0,1,2):
        for sc,tag in (('src',''),('tgt','_tgt')):
            run(f'{nme}|freeze{k}{tag}',df,O,lambda X,Y,Q,rs,k=k,O=O,sc=sc:freeze(source(O),X,Y,Q,k,sc,'ft'))
print('DONE')
