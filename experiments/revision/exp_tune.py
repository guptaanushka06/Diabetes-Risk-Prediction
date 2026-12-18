from common import *
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import ExtraTreesClassifier
from src.config import MODELS
import lightgbm as lgb
d=get_data(); log('data ready',d['Xr'].shape,d['Xir'].shape)
yte=d['yte'].values.astype(int); yiv=d['yiv'].values.astype(int)
resf=OUT+'tune_results.json'
R={}
def fit_pred(make, scale=False, sw=False, ordinal=False):
    outs=[]
    for Xa,ya,Xb in ((d['Xir'],d['yir'],d['Xiv']),(d['Xr'],d['yr'],d['Xte'])):
        Xa2,Xb2=Xa,Xb
        if scale:
            sc=StandardScaler().fit(Xa); Xa2=sc.transform(Xa); Xb2=sc.transform(Xb)
        if ordinal:
            ps=[]
            for k in (0,1):
                m=make(); yy=(ya.values>k).astype(int)
                if sw: m.fit(Xa2,yy,sample_weight=compute_sample_weight('balanced',yy))
                else: m.fit(Xa2,yy)
                ps.append(m.predict_proba(Xb2)[:,1])
            g0,g1=ps; g1=np.minimum(g1,g0)
            P=np.c_[1-g0,g0-g1,g1]
        else:
            m=make()
            if sw: m.fit(Xa2,ya,sample_weight=compute_sample_weight('balanced',ya))
            else: m.fit(Xa2,ya)
            P=m.predict_proba(Xb2)
        outs.append(P)
    return outs
def run(name,make,**kw):
    if name in R: log('skip',name); return
    t=time.time(); pv,pt=fit_pred(make,**kw)
    w,fv=tune_w(yiv,pv); ws=tune_w_screen(yiv,pv); np.save(OUT+'val_'+name.replace(' ','_')+'.npy',pv)
    ps_=apply_w(pt,ws)
    pd_=pt.argmax(1); pt_=apply_w(pt,w)
    R[name]=dict(default=metrics(yte,pd_,pt),tuned=metrics(yte,pt_,pt),w=list(w),val_f1m=fv,
        boot_default=boot(yte,pd_),boot_tuned=boot(yte,pt_),cm_default=confusion_matrix(yte,pd_).tolist(),cm_tuned=confusion_matrix(yte,pt_).tolist(),screen=metrics(yte,ps_,pt),w_screen=list(ws),boot_screen=boot(yte,ps_),cm_screen=confusion_matrix(yte,ps_).tolist(),secs=time.time()-t)
    np.save(OUT+'proba_'+name.replace(' ','_')+'.npy',pt)
    json.dump(R,open(resf,'w')); log(name,'done',round(time.time()-t),'w=',np.round(w,2),
        'def acc %.4f f1m %.4f r1 %.3f | tuned f1m %.4f r1 %.3f acc %.4f | screen r1 %.3f p1 %.3f acc %.4f f1m %.4f'%(R[name]['default']['acc'],R[name]['default']['f1m'],R[name]['default']['rec'][1],R[name]['tuned']['f1m'],R[name]['tuned']['rec'][1],R[name]['tuned']['acc'],R[name]['screen']['rec'][1],R[name]['screen']['prec'][1],R[name]['screen']['acc'],R[name]['screen']['f1m']))
M=MODELS
run('Logistic Regression',lambda:copy.deepcopy(M['Logistic Regression']),scale=True)
run('LightGBM',lambda:copy.deepcopy(M['LightGBM']))
run('XGBoost',lambda:copy.deepcopy(M['XGBoost']),sw=True)
run('CatBoost',lambda:copy.deepcopy(M['CatBoost']))
# ordinal (Frank & Hall) with LightGBM and LR
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
run('Ordinal LightGBM',lambda:LGBMClassifier(n_estimators=200,learning_rate=0.1,max_depth=8,num_leaves=63,random_state=42,verbose=-1,class_weight='balanced'),ordinal=True)
run('Ordinal LR',lambda:LogisticRegression(C=0.01,max_iter=2000,class_weight='balanced',random_state=42),ordinal=True,scale=True)
run('Random Forest',lambda:copy.deepcopy(M['Random Forest']))
run('Extra Trees',lambda:ExtraTreesClassifier(n_estimators=300,class_weight='balanced',random_state=42,n_jobs=-1))
log('ALL DONE')
