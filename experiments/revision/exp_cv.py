from common import *
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import ExtraTreesClassifier
from imblearn.over_sampling import SMOTE
from src.config import MODELS
loader=DataLoader(); df=loader.load_dataset(); df=loader.remove_duplicates()
pp=DataPreprocessing(); df=pp.engineer_features(df)
X=df.drop('Diabetes_012',axis=1); y=df['Diabetes_012'].astype(int)
Xs,_,ys,_=train_test_split(X,y,train_size=30000,stratify=y,random_state=42)
Xs=Xs.reset_index(drop=True); ys=ys.reset_index(drop=True); log('sample',Xs.shape,ys.value_counts().to_dict())
rskf=RepeatedStratifiedKFold(n_splits=5,n_repeats=2,random_state=42)
mk={'Logistic Regression':lambda:copy.deepcopy(MODELS['Logistic Regression']),
    'Random Forest':lambda:copy.deepcopy(MODELS['Random Forest']),
    'XGBoost':lambda:copy.deepcopy(MODELS['XGBoost']),
    'LightGBM':lambda:copy.deepcopy(MODELS['LightGBM']),
    'CatBoost':lambda:copy.deepcopy(MODELS['CatBoost']),
    'Extra Trees':lambda:ExtraTreesClassifier(n_estimators=300,class_weight='balanced',random_state=42,n_jobs=-1)}
res={k:[] for k in mk}
for fi,(a,b) in enumerate(rskf.split(Xs,ys)):
    Xa,ya,Xb,yb=Xs.iloc[a],ys.iloc[a],Xs.iloc[b],ys.iloc[b]
    Xr,yr=SMOTE(random_state=42).fit_resample(Xa,ya)
    for name,f in mk.items():
        m=f(); A,B=Xr,Xb
        if name=='Logistic Regression':
            sc=StandardScaler().fit(Xr); A=sc.transform(Xr); B=sc.transform(Xb)
        if name=='XGBoost': m.fit(A,yr,sample_weight=compute_sample_weight('balanced',yr))
        else: m.fit(A,yr)
        P=m.predict_proba(B); pr=P.argmax(1); mt=metrics(yb,pr,P)
        res[name].append(dict(acc=mt['acc'],f1m=mt['f1m'],recm=mt['recm'],prem=mt['prem'],f1w=mt['f1w'],auc=mt['auc'],rec1=mt['rec'][1],prec1=mt['prec'][1],f11=mt['f1c'][1]))
    log('fold',fi,'done'); json.dump(res,open(OUT+'cv_results.json','w'))
log('CV DONE')
