from common import *
from sklearn.preprocessing import StandardScaler
from src.config import MODELS
d=get_data(); pp=DataPreprocessing(); yte=d['yte'].values.astype(int)
resf=OUT+'sampler_results.json'; R=json.load(open(resf)) if os.path.exists(resf) else {}
for method in ['borderline','smote_tomek']:
    Xr,yr=pp.apply_smote(d['Xtr'],d['ytr'],method=method); log(method,'resampled',Xr.shape)
    sc=StandardScaler().fit(Xr)
    for name in ['Logistic Regression','Random Forest','XGBoost','LightGBM','CatBoost']:
        key=method+'|'+name
        if key in R: continue
        m=copy.deepcopy(MODELS[name]); A,B=Xr,d['Xte']
        if name=='Logistic Regression': A=sc.transform(Xr); B=sc.transform(d['Xte'])
        if name=='XGBoost': m.fit(A,yr,sample_weight=compute_sample_weight('balanced',yr))
        else: m.fit(A,yr)
        P=m.predict_proba(B); R[key]=metrics(yte,P.argmax(1),P); json.dump(R,open(resf,'w'))
        log(key,round(R[key]['acc'],4),round(R[key]['f1m'],4))
log('SAMPLERS DONE')
