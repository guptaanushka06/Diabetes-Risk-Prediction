"""
Multi-seed FT-Transformer / TabTransformer runs for the BRFSS2015 diabetes paper.

What it does
------------
1. Loads the CDC BRFSS2015 3-class CSV, removes duplicates, adds the three engineered
   features, makes the SAME stratified 80/20 split as the paper (random_state=42).
2. Oversamples the TRAINING part only (SMOTE, after the split).
3. For every seed in SEEDS and both models:
     a) trains on the oversampled training set, saves test-set class probabilities
        (probs/<model>_seed<k>.npy)  -> needed for decision-rule / CI analysis;
     b) (optional, TUNE_RULE=True) trains a second copy on a 75% inner split, predicts the
        untouched 25% validation part and saves those probabilities
        (probs/<model>_seed<k>_val.npy) so the class-weight rule can be tuned
        WITHOUT touching the test set.
4. Summarises mean +/- SD over seeds (default rule and tuned rule) and writes
   transformer_multiseed_summary.csv / .json.

Run in Google Colab (GPU runtime):
    !pip install -q pytorch_tabular imbalanced-learn scikit-learn pandas numpy
    !python transformer_multiseed.py --csv diabetes_012_health_indicators_BRFSS2015.csv --seeds 0 1 2 3 4
Quick smoke test (CPU, 1 epoch, 4000 rows):
    python transformer_multiseed.py --csv <csv> --seeds 0 --epochs 1 --subsample 4000 --no_tune
Re-run only the analysis from saved probabilities:
    python transformer_multiseed.py --csv <csv> --seeds 0 1 2 3 4 --analyse_only
"""
import argparse, json, os, time, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, f1_score, recall_score, precision_score, roc_auc_score,
                             average_precision_score)
from imblearn.over_sampling import SMOTE

TARGET = "Diabetes_012"
RANDOM_STATE = 42
CAT_COLS = ["HighBP", "HighChol", "CholCheck", "Smoker", "Stroke", "HeartDiseaseorAttack", "PhysActivity",
            "Fruits", "Veggies", "HvyAlcoholConsump", "AnyHealthcare", "NoDocbcCost", "DiffWalk", "Sex",
            "BP_Chol_Risk", "BMI_Category", "GenHlth", "Age", "Education", "Income"]
NUM_COLS = ["BMI", "MentHlth", "PhysHlth", "UnhealthyDays"]


# ----------------------------------------------------------------------------- data
def load_data(csv, subsample=None):
    df = pd.read_csv(csv).drop_duplicates().reset_index(drop=True)
    df["BMI_Category"] = pd.cut(df["BMI"], bins=[0, 18.5, 25, 30, 100], labels=[0, 1, 2, 3]).astype(int)
    df["UnhealthyDays"] = df["MentHlth"] + df["PhysHlth"]
    df["BP_Chol_Risk"] = df["HighBP"] * df["HighChol"]
    df[TARGET] = df[TARGET].astype(int)
    for c in CAT_COLS:                       # embeddings need integer category codes
        df[c] = df[c].astype(int)
    if subsample:
        df = df.sample(subsample, random_state=0).reset_index(drop=True)
    X, y = df.drop(TARGET, axis=1), df[TARGET]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y)
    return Xtr, Xte, ytr, yte


def oversample(X, y):
    k = max(1, min(5, int(y.value_counts().min()) - 1))
    Xr, yr = SMOTE(random_state=RANDOM_STATE, k_neighbors=k).fit_resample(X, y)
    for c in CAT_COLS:                       # SMOTE interpolates -> round back to valid categories
        Xr[c] = np.rint(Xr[c]).astype(int)
    Xr["BMI_Category"] = pd.cut(Xr["BMI"], bins=[0, 18.5, 25, 30, 1000], labels=[0, 1, 2, 3]).astype(int)
    Xr["UnhealthyDays"] = Xr["MentHlth"] + Xr["PhysHlth"]
    Xr["BP_Chol_Risk"] = Xr["HighBP"] * Xr["HighChol"]
    return Xr, yr


# ----------------------------------------------------------------------------- model
def make_model(name, seed, epochs, batch, lr):
    from pytorch_tabular import TabularModel
    from pytorch_tabular.config import DataConfig, OptimizerConfig, TrainerConfig
    from pytorch_tabular.models import FTTransformerConfig, TabTransformerConfig
    data_cfg = DataConfig(target=[TARGET], continuous_cols=NUM_COLS, categorical_cols=CAT_COLS)
    trainer_cfg = TrainerConfig(batch_size=batch, max_epochs=epochs, min_epochs=1, seed=seed,
                                accelerator="auto", devices=1, early_stopping="valid_loss",
                                early_stopping_patience=3, checkpoints="valid_loss", load_best=True,
                                progress_bar="none", trainer_kwargs=dict(enable_model_summary=False))
    opt_cfg = OptimizerConfig()
    common = dict(task="classification", learning_rate=lr, metrics=["accuracy"], metrics_prob_input=[False])
    if name == "FT-Transformer":
        model_cfg = FTTransformerConfig(input_embed_dim=32, num_attn_blocks=3, num_heads=4, **common)
    else:
        model_cfg = TabTransformerConfig(input_embed_dim=32, num_attn_blocks=3, num_heads=4, **common)
    return TabularModel(data_config=data_cfg, model_config=model_cfg, optimizer_config=opt_cfg,
                        trainer_config=trainer_cfg, verbose=False)


def fit_predict(name, seed, Xa, ya, Xb, epochs, batch, lr):
    """Train on (Xa, ya) with an internal 10% early-stopping split, return class probabilities for Xb."""
    train = Xa.copy(); train[TARGET] = ya.values
    tr, va = train_test_split(train, test_size=0.10, random_state=seed, stratify=train[TARGET])
    try:
        import lightning.pytorch as pl
    except ImportError:
        import pytorch_lightning as pl
    pl.seed_everything(seed, workers=True)
    m = make_model(name, seed, epochs, batch, lr)
    m.fit(train=tr, validation=va)
    out = m.predict(Xb.copy().assign(**{TARGET: 0}))
    cols = sorted(c for c in out.columns if c.endswith("_probability"))
    P = out[cols].values.astype(np.float32)
    assert P.shape[1] == 3, f"expected 3 probability columns, got {cols}"
    return P


# ----------------------------------------------------------------------------- metrics
def apply_w(P, w): return np.argmax(P * np.asarray(w)[None, :], axis=1)


def tune_w(yv, Pv):
    best, bw = -1, (1, 1, 1)
    for w1 in np.geomspace(0.25, 64, 17):
        for w2 in np.geomspace(0.25, 4, 9):
            f = f1_score(yv, apply_w(Pv, (1, w1, w2)), average="macro")
            if f > best: best, bw = f, (1.0, w1, w2)
    return bw


def metrics(y, pred, P):
    return dict(acc=accuracy_score(y, pred), f1w=f1_score(y, pred, average="weighted"),
                f1m=f1_score(y, pred, average="macro"), recm=recall_score(y, pred, average="macro"),
                rec_pre=recall_score(y, pred, labels=[1], average=None, zero_division=0)[0],
                prec_pre=precision_score(y, pred, labels=[1], average=None, zero_division=0)[0],
                auc=roc_auc_score(y, P, multi_class="ovr", average="weighted"),
                ap_pre=average_precision_score((y == 1).astype(int), P[:, 1]))


def analyse(yte, seeds, models, outdir):
    rows, raw = [], {}
    for name in models:
        for rule in ("argmax", "tuned"):
            ms = []
            for s in seeds:
                f = f"{outdir}/probs/{name}_seed{s}.npy"
                if not os.path.exists(f): continue
                P = np.load(f)
                if rule == "argmax": pred = P.argmax(1)
                else:
                    fv = f"{outdir}/probs/{name}_seed{s}_val.npy"
                    yv = np.load(f"{outdir}/probs/yval.npy")
                    if not os.path.exists(fv): continue
                    pred = apply_w(P, tune_w(yv, np.load(fv)))
                ms.append(metrics(yte, pred, P))
            if not ms: continue
            raw[f"{name}|{rule}"] = ms
            r = dict(model=name, rule=rule, n_seeds=len(ms))
            for k in ms[0]:
                v = np.array([m[k] for m in ms]); r[k] = f"{v.mean():.4f} +/- {v.std(ddof=1) if len(v) > 1 else 0:.4f}"
            rows.append(r)
    df = pd.DataFrame(rows); print(df.to_string(index=False))
    df.to_csv(f"{outdir}/transformer_multiseed_summary.csv", index=False)
    json.dump(raw, open(f"{outdir}/transformer_multiseed_raw.json", "w"), indent=1, default=float)


# ----------------------------------------------------------------------------- main
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", default=".")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--models", nargs="+", default=["FT-Transformer", "TabTransformer"])
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--subsample", type=int, default=None, help="debug: use only N rows")
    ap.add_argument("--no_tune", action="store_true", help="skip the inner-split run for the decision rule")
    ap.add_argument("--analyse_only", action="store_true")
    a = ap.parse_args()
    os.makedirs(f"{a.out}/probs", exist_ok=True)
    Xtr, Xte, ytr, yte = load_data(a.csv, a.subsample)
    print("train", Xtr.shape, "test", Xte.shape, "test class counts", np.bincount(yte))
    Xit, Xiv, yit, yiv = train_test_split(Xtr, ytr, test_size=0.25, random_state=RANDOM_STATE, stratify=ytr)
    np.save(f"{a.out}/probs/yval.npy", yiv.values); np.save(f"{a.out}/probs/ytest.npy", yte.values)
    if not a.analyse_only:
        Xr, yr = oversample(Xtr, ytr)
        Xir, yir = (None, None) if a.no_tune else oversample(Xit, yit)
        for s in a.seeds:
            for name in a.models:
                f = f"{a.out}/probs/{name}_seed{s}.npy"
                if not os.path.exists(f):
                    t = time.time(); P = fit_predict(name, s, Xr, yr, Xte, a.epochs, a.batch, a.lr)
                    np.save(f, P)
                    print(f"{name} seed {s}: acc {accuracy_score(yte, P.argmax(1)):.4f} "
                          f"macroF1 {f1_score(yte, P.argmax(1), average='macro'):.4f} ({time.time()-t:.0f}s)", flush=True)
                fv = f"{a.out}/probs/{name}_seed{s}_val.npy"
                if not a.no_tune and not os.path.exists(fv):
                    np.save(fv, fit_predict(name, s, Xir, yir, Xiv, a.epochs, a.batch, a.lr))
    analyse(yte.values, a.seeds, a.models, a.out)
