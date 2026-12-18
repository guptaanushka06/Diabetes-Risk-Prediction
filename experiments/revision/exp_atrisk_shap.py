"""At-risk (Prediabetic + Diabetic vs Healthy) detection and global SHAP importance.

Run AFTER exp_extra.py (it needs the saved test-set probabilities proba_<model>.npy in results/).
Outputs: results/atrisk_results.json, results/shap_importance.json, results/shap_importance.png
"""
from common import *
from sklearn.metrics import roc_curve
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import shap
from src.config import MODELS
d = get_data(); yte = d['yte'].values.astype(int); ar = (yte > 0).astype(int)
CL = ['Logistic Regression', 'Random Forest', 'XGBoost', 'LightGBM', 'CatBoost']
R = {}
for n in CL:
    P = np.load(OUT + 'proba_' + n.replace(' ', '_') + '.npy'); s = 1 - P[:, 0]   # P(at risk) = 1 - P(Healthy)
    fpr, tpr, _ = roc_curve(ar, s)
    R[n] = dict(auc_atrisk=float(roc_auc_score(ar, s)), sens_at_spec80=float(np.interp(0.20, fpr, tpr)),
                auc_pre=float(roc_auc_score((yte == 1).astype(int), P[:, 1])),
                auc_dia=float(roc_auc_score((yte == 2).astype(int), P[:, 2])))
    log(n, {k: round(v, 3) for k, v in R[n].items()})
json.dump(R, open(OUT + 'atrisk_results.json', 'w'), indent=1)
# ---- global SHAP importance, Diabetic class, LightGBM trained on the SMOTE training partition
m = copy.deepcopy(MODELS['LightGBM']); m.fit(d['Xr'], d['yr'])
Xs = d['Xte'].sample(3000, random_state=RANDOM_STATE)
sv = shap.TreeExplainer(m).shap_values(Xs)
sv = sv[2] if isinstance(sv, list) else (sv[:, :, 2] if sv.ndim == 3 else sv)
imp = pd.Series(np.abs(sv).mean(0), index=Xs.columns).sort_values(ascending=False)
json.dump({k: float(v) for k, v in imp.items()}, open(OUT + 'shap_importance.json', 'w'), indent=1)
top = imp.head(12)[::-1]; eng = {'BMI_Category', 'UnhealthyDays', 'BP_Chol_Risk'}
plt.figure(figsize=(4.2, 3.6)); plt.barh(top.index, top.values, color=['#c0504d' if i in eng else '#3b6ea5' for i in top.index])
plt.xlabel('Mean |SHAP|, Diabetic class (red = engineered)'); plt.tight_layout(); plt.savefig(OUT + 'shap_importance.png', dpi=200)
log('top features', imp.head(8).round(3).to_dict())
