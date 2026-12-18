# Extra experiments for the revision: significance tests, calibration, subgroup analysis.
from common import *
from sklearn.preprocessing import StandardScaler
from sklearn.isotonic import IsotonicRegression
from src.config import MODELS
d=get_data(); log('data',d['Xr'].shape)
yte=d['yte'].values.astype(int); yiv=d['yiv'].values.astype(int)
TR=json.load(open(OUT+'tune_results.json'))
CL=['Logistic Regression','Random Forest','XGBoost','LightGBM','CatBoost']
def fit(name,Xa,ya,Xb):
    m=copy.deepcopy(MODELS[name]); Xa2,Xb2=Xa,Xb
    if name=='Logistic Regression':
        sc=StandardScaler().fit(Xa); Xa2=sc.transform(Xa); Xb2=sc.transform(Xb)
    if name=='XGBoost': m.fit(Xa2,ya,sample_weight=compute_sample_weight('balanced',ya))
    else: m.fit(Xa2,ya)
    return m.predict_proba(Xb2)
P={}
for n in CL:
    f=OUT+'proba_'+n.replace(' ','_')+'.npy'
    if os.path.exists(f): P[n]=np.load(f)
    else:
        t=time.time(); P[n]=fit(n,d['Xr'],d['yr'],d['Xte']); np.save(f,P[n]); log(n,'fit',round(time.time()-t))
    a=accuracy_score(yte,P[n].argmax(1)); log(n,'acc',round(a,4),'saved',round(TR[n]['default']['acc'],4))
W={n:TR[n]['w'] for n in CL}
pred={n:P[n].argmax(1) for n in CL}; predt={n:apply_w(P[n],W[n]) for n in CL}
R={}
# ---- 1. significance: McNemar on correctness + paired bootstrap of macro-F1 differences vs CatBoost
from scipy.stats import chi2
def mcnemar(a,b):
    ca=(a==yte); cb=(b==yte); n01=int((ca&~cb).sum()); n10=int((~ca&cb).sum())
    s=(abs(n01-n10)-1)**2/max(n01+n10,1); return dict(n01=n01,n10=n10,p=float(chi2.sf(s,1)))
def mf1(y,p):
    cm=np.bincount(y*3+p,minlength=9).reshape(3,3); tp=np.diag(cm); pr=cm.sum(0); rc=cm.sum(1)
    Pp=np.divide(tp,pr,out=np.zeros(3),where=pr>0); Rr=np.divide(tp,rc,out=np.zeros(3),where=rc>0)
    return np.divide(2*Pp*Rr,Pp+Rr,out=np.zeros(3),where=(Pp+Rr)>0).mean()
rng=np.random.default_rng(1); B=1000; n=len(yte); idx=[rng.integers(0,n,n) for _ in range(B)]
def pboot(pa,pb):
    dd=np.array([mf1(yte[i],pa[i])-mf1(yte[i],pb[i]) for i in idx]); return [float(np.percentile(dd,2.5)),float(np.percentile(dd,97.5)),float(mf1(yte,pa)-mf1(yte,pb))]
R['signif']={}
for n in CL:
    if n=='CatBoost': continue
    R['signif'][n]=dict(mcnemar=mcnemar(pred['CatBoost'],pred[n]),mcnemar_tuned=mcnemar(predt['CatBoost'],predt[n]),
        dF1_default=pboot(pred['CatBoost'],pred[n]),dF1_tuned=pboot(predt['CatBoost'],predt[n]))
    log('signif',n,R['signif'][n])
# tuned vs default within model
R['rule_gain']={n:pboot(predt[n],pred[n]) for n in CL}
log('rule gain',{k:np.round(v,3).tolist() for k,v in R['rule_gain'].items()})
# ---- 2. calibration
def ece(conf,corr,bins=15):
    e=0; edges=np.linspace(0,1,bins+1)
    for lo,hi in zip(edges[:-1],edges[1:]):
        m=(conf>lo)&(conf<=hi)
        if m.any(): e+=m.mean()*abs(corr[m].mean()-conf[m].mean())
    return float(e)
def calib(Pm):
    Y=np.eye(3)[yte]; br=float(((Pm-Y)**2).sum(1).mean())
    conf=Pm.max(1); corr=(Pm.argmax(1)==yte).astype(float)
    return dict(brier=br,ece=ece(conf,corr),mean_p=Pm.mean(0).tolist(),ece_dia=ece(Pm[:,2],(yte==2).astype(float)),
        brier_dia=float(((Pm[:,2]-(yte==2))**2).mean()))
R['calib_raw']={n:calib(P[n]) for n in CL}
R['prevalence']=(np.bincount(yte)/len(yte)).tolist()
# isotonic recalibration fitted on the inner validation split (model refit on inner resampled training data)
R['calib_iso']={}; PC={}
for n in ('LightGBM','CatBoost'):
    pv=fit(n,d['Xir'],d['yir'],d['Xiv']); Q=np.zeros_like(P[n])
    for k in range(3):
        iso=IsotonicRegression(out_of_bounds='clip',y_min=0,y_max=1).fit(pv[:,k],(yiv==k).astype(float)); Q[:,k]=iso.predict(P[n][:,k])
    Q=Q/np.clip(Q.sum(1,keepdims=True),1e-9,None); PC[n]=Q; R['calib_iso'][n]=calib(Q)
    R['calib_iso'][n]['acc']=float(accuracy_score(yte,Q.argmax(1))); R['calib_iso'][n]['f1m']=float(f1_score(yte,Q.argmax(1),average='macro'))
    log('calib',n,'raw',R['calib_raw'][n]['brier'],R['calib_raw'][n]['ece'],'iso',R['calib_iso'][n]['brier'],R['calib_iso'][n]['ece'])
    np.save(OUT+'proba_iso_'+n+'.npy',Q)
# risk score calibration: mean score vs actual expected score by decile
def score(Pm): return np.minimum(100,np.round(50*Pm[:,1]+100*Pm[:,2]))
R['score_mean_raw']={n:float(score(P[n]).mean()) for n in CL}
R['score_mean_iso']={n:float(score(PC[n]).mean()) for n in PC}
R['score_true_mean']=float((50*(yte==1)+100*(yte==2)).mean())
# ---- 3. subgroup analysis (age / income / sex) for LightGBM and CatBoost
from sklearn.metrics import roc_auc_score
Xte=d['Xte'].reset_index(drop=True)
groups={'Age 18-44':Xte['Age']<=5,'Age 45-64':(Xte['Age']>=6)&(Xte['Age']<=9),'Age 65+':Xte['Age']>=10,
 'Income low (1-4)':Xte['Income']<=4,'Income mid (5-6)':(Xte['Income']>=5)&(Xte['Income']<=6),'Income high (7-8)':Xte['Income']>=7,
 'Female':Xte['Sex']==0,'Male':Xte['Sex']==1}
R['fair']={}
for n in ('LightGBM','CatBoost'):
    R['fair'][n]={}
    for g,mask in groups.items():
        m=mask.values; y=yte[m]; pr=predt[n][m]; ar=(y>0).astype(int); sc=1-P[n][m][:,0]
        flag=(pr>0).astype(int)
        R['fair'][n][g]=dict(n=int(m.sum()),prev_atrisk=float(ar.mean()),prev_dia=float((y==2).mean()),auc=float(roc_auc_score(ar,sc)),
            sens=float(flag[ar==1].mean()),fpr=float(flag[ar==0].mean()),dia_rec=float((pr[y==2]==2).mean()),flag_rate=float(flag.mean()),macro_f1=float(f1_score(y,pr,average='macro')))
    log('fair',n,{g:(round(v['auc'],3),round(v['sens'],3),round(v['fpr'],3)) for g,v in R['fair'][n].items()})
json.dump(R,open(OUT+'extra_results.json','w'),indent=1,default=float); log('EXTRA DONE')
