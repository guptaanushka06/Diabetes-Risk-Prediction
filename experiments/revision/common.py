"""Shared helpers for the revision experiments (run the scripts from anywhere; paths are relative to this file)."""
import sys, os, warnings, pickle, json, time
warnings.filterwarnings('ignore')
HERE=os.path.dirname(os.path.abspath(__file__))
REPO=os.path.dirname(os.path.dirname(HERE))   # repo root (experiments/revision/ -> root)
sys.path.insert(0, REPO); os.chdir(REPO)
import numpy as np, pandas as pd
from sklearn.metrics import (accuracy_score, f1_score, recall_score, precision_score, roc_auc_score,
    confusion_matrix, average_precision_score, cohen_kappa_score, precision_recall_fscore_support)
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_sample_weight
from src.data_loader import DataLoader
from src.preprocessing import DataPreprocessing
from src.config import RANDOM_STATE
import copy

OUT=os.path.join(HERE,'results')+os.sep
os.makedirs(OUT,exist_ok=True)
def log(*a):
    print(time.strftime('%H:%M:%S'),*a,flush=True)

def get_data():
    f=OUT+'data.pkl'
    if os.path.exists(f): return pickle.load(open(f,'rb'))
    loader=DataLoader(); df=loader.load_dataset(); df=loader.remove_duplicates()
    pp=DataPreprocessing()
    Xtr,Xte,ytr,yte=pp.split(df)
    # inner split for validation-based tuning
    Xit,Xiv,yit,yiv=train_test_split(Xtr,ytr,test_size=0.25,random_state=RANDOM_STATE,stratify=ytr)
    Xr,yr=pp.apply_smote(Xtr,ytr,method='smote')
    Xir,yir=pp.apply_smote(Xit,yit,method='smote')
    d=dict(Xtr=Xtr,Xte=Xte,ytr=ytr,yte=yte,Xiv=Xiv,yiv=yiv,Xr=Xr,yr=yr,Xir=Xir,yir=yir)
    pickle.dump(d,open(f,'wb')); return d

def metrics(y,pred,proba=None):
    y=np.asarray(y).astype(int); pred=np.asarray(pred).astype(int)
    p,r,f,_=precision_recall_fscore_support(y,pred,labels=[0,1,2],zero_division=0)
    d=dict(acc=accuracy_score(y,pred),f1w=f1_score(y,pred,average='weighted'),f1m=f1_score(y,pred,average='macro'),
        recm=recall_score(y,pred,average='macro'),prem=precision_score(y,pred,average='macro',zero_division=0),
        prec=list(p),rec=list(r),f1c=list(f),qwk=cohen_kappa_score(y,pred,weights='quadratic'),mae=float(np.abs(y-pred).mean()))
    if proba is not None:
        d['auc']=roc_auc_score(y,proba,multi_class='ovr',average='weighted')
        d['ap_pre']=average_precision_score((y==1).astype(int),proba[:,1])
    return d

def apply_w(proba,w): return np.argmax(proba*np.asarray(w)[None,:],axis=1)

def tune_w(yv,pv):
    best=(-1,None)
    for w1 in np.geomspace(0.25,64,17):
        for w2 in np.geomspace(0.25,4,9):
            w=(1.0,w1,w2); f=f1_score(yv,apply_w(pv,w),average='macro')
            if f>best[0]: best=(f,w)
    return best[1],best[0]

def boot(y,pred,B=500,seed=0):
    rng=np.random.default_rng(seed); y=np.asarray(y).astype(int); pred=np.asarray(pred).astype(int); n=len(y); out=[]
    for _ in range(B):
        i=rng.integers(0,n,n)
        cm=np.bincount(y[i]*3+pred[i],minlength=9).reshape(3,3)
        tp=np.diag(cm); pr=cm.sum(0); rc=cm.sum(1)
        P=np.divide(tp,pr,out=np.zeros(3),where=pr>0); R=np.divide(tp,rc,out=np.zeros(3),where=rc>0)
        F=np.divide(2*P*R,P+R,out=np.zeros(3),where=(P+R)>0)
        out.append((F.mean(),R[1],tp.sum()/n))
    a=np.array(out); lo=np.percentile(a,2.5,axis=0); hi=np.percentile(a,97.5,axis=0)
    return dict(f1m=[lo[0],hi[0]],rec_pre=[lo[1],hi[1]],acc=[lo[2],hi[2]])

def tune_w_screen(yv,pv,target=0.40):
    best=(-1,None); fb=(-1,None)
    for w1 in np.geomspace(0.25,128,25):
        for w2 in np.geomspace(0.25,4,9):
            w=(1.0,w1,w2); pr=apply_w(pv,w)
            r1=((pr==1)&(yv==1)).sum()/max((yv==1).sum(),1)
            f=f1_score(yv,pr,average='macro')
            if r1>=target and f>best[0]: best=(f,w)
            if r1>fb[0]: fb=(r1,w)
    return (best[1] if best[1] is not None else fb[1])
