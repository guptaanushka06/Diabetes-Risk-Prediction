from common import *
from sklearn.ensemble import ExtraTreesClassifier
from imblearn.over_sampling import SMOTE
d=get_data(); yte=d['yte'].values.astype(int); out={}
# (a) leakage-free: SMOTE after split (same split as all other experiments), test untouched
m=ExtraTreesClassifier(n_estimators=100,class_weight='balanced',random_state=42,n_jobs=-1).fit(d['Xr'],d['yr'])
P=m.predict_proba(d['Xte']); out['post_split']=metrics(yte,P.argmax(1),P); log('post-split',out['post_split']['acc'],out['post_split']['f1m'])
del m,P; import gc; xtr,xte,ytr_,yte_=d['Xtr'],d['Xte'],d['ytr'],d['yte']; del d; gc.collect()
# (b) leaky: SMOTE on the entire dataset BEFORE splitting; test set then contains synthetic points derived from training neighbours
Xall=pd.concat([xtr,xte]); yall=pd.concat([ytr_,yte_])
Xl,yl=SMOTE(random_state=42).fit_resample(Xall,yall); Xl=Xl.astype('float32'); log('leaky smote',Xl.shape)
Xa,Xb,ya,yb=train_test_split(Xl,yl,test_size=0.2,random_state=42,stratify=yl)
m=ExtraTreesClassifier(n_estimators=100,class_weight='balanced',random_state=42,n_jobs=-1).fit(Xa,ya)
P=m.predict_proba(Xb); out['pre_split_leaky']=metrics(yb.values.astype(int),P.argmax(1),P); out['leaky_sizes']=[len(Xa),len(Xb)]
log('leaky',out['pre_split_leaky']['acc'],out['pre_split_leaky']['f1m'])
json.dump(out,open(OUT+'leak_results.json','w')); log('LEAK DONE')
