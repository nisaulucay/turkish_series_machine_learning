"""Ek karşılaştırma: seçimi YALNIZ eğitim üzerindeki 5-katlı CV ile yap, test'i sadece kazanan(lar) için bir kez ölç."""
import sys, time, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from sklearn.model_selection import train_test_split, StratifiedKFold, KFold, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.svm import SVC, SVR
from sklearn.ensemble import (RandomForestClassifier, RandomForestRegressor, ExtraTreesClassifier,
                              ExtraTreesRegressor, HistGradientBoostingClassifier, HistGradientBoostingRegressor)
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.metrics import f1_score, accuracy_score, mean_squared_error, mean_absolute_error, r2_score
from common import *

which = sys.argv[1]
S = SEED
if which == "clf":
    df = load_clean(); df = df[df["drama"].notna()].reset_index(drop=True)
    X, y = df[NUM + CAT], df["drama"].astype(int)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=S)
    cv = StratifiedKFold(5, shuffle=True, random_state=S); scoring = "f1"; pre = lambda: make_preprocessor()
    cands = {
     "Baseline": (DummyClassifier(strategy="most_frequent"), {}),
     "Lojistik Regresyon": (LogisticRegression(max_iter=3000), {"m__C": [0.1, 1, 10], "m__class_weight": [None, "balanced"]}),
     "KNN": (KNeighborsClassifier(), {"m__n_neighbors": [5, 15, 31], "m__weights": ["uniform", "distance"]}),
     "SVM (RBF)": (SVC(random_state=S), {"m__C": [1, 10], "m__class_weight": [None, "balanced"]}),
     "Random Forest": (RandomForestClassifier(n_estimators=200, random_state=S, n_jobs=2), {"m__max_depth": [8, None], "m__class_weight": [None, "balanced"]}),
     "Extra Trees": (ExtraTreesClassifier(n_estimators=300, random_state=S, n_jobs=2), {"m__max_depth": [8, None], "m__class_weight": [None, "balanced"]}),
     "Gradient Boosting (Hist)": (HistGradientBoostingClassifier(random_state=S), {"m__learning_rate": [0.05, 0.1], "m__max_depth": [3, None], "m__class_weight": [None, "balanced"]}),
     "ANN (MLP)": (MLPClassifier(max_iter=1500, random_state=S), {"m__hidden_layer_sizes": [(64, 32), (128, 64)], "m__alpha": [1e-4, 1e-1]}),
    }
    def test_metrics(m):
        p, pt = m.predict(X_te), m.predict(X_tr)
        return dict(Egitim_F1=f1_score(y_tr, pt), Test_F1=f1_score(y_te, p), Test_Acc=accuracy_score(y_te, p))
    sign = 1
else:
    df = load_clean(); df = df[df["rating"].notna()].reset_index(drop=True)
    X, y = df[NUM + CAT + ["votes"]], df["rating"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=S)
    cv = KFold(5, shuffle=True, random_state=S); scoring = "neg_root_mean_squared_error"; pre = lambda: make_preprocessor(extra_num=("votes",))
    cands = {
     "Baseline": (DummyRegressor(), {}),
     "Ridge": (Ridge(), {"m__alpha": [1, 10, 100]}),
     "KNN": (KNeighborsRegressor(), {"m__n_neighbors": [5, 15, 31], "m__weights": ["uniform", "distance"]}),
     "SVR (RBF)": (SVR(), {"m__C": [1, 10], "m__epsilon": [0.1, 0.5]}),
     "Random Forest": (RandomForestRegressor(n_estimators=300, random_state=S, n_jobs=2), {"m__max_depth": [8, None], "m__min_samples_leaf": [1, 5]}),
     "Extra Trees": (ExtraTreesRegressor(n_estimators=300, random_state=S, n_jobs=2), {"m__max_depth": [8, None], "m__min_samples_leaf": [1, 5]}),
     "Gradient Boosting (Hist)": (HistGradientBoostingRegressor(random_state=S), {"m__learning_rate": [0.03, 0.1], "m__max_depth": [3, None], "m__min_samples_leaf": [20, 50]}),
     "ANN (MLP)": (MLPRegressor(max_iter=1500, random_state=S), {"m__hidden_layer_sizes": [(32,), (64, 32)], "m__alpha": [1e-2, 1]}),
    }
    def test_metrics(m):
        p, pt = m.predict(X_te), m.predict(X_tr)
        return dict(Egitim_RMSE=np.sqrt(mean_squared_error(y_tr, pt)), Test_RMSE=np.sqrt(mean_squared_error(y_te, p)),
                    Test_MAE=mean_absolute_error(y_te, p), Test_R2=r2_score(y_te, p))

rows, fitted = [], {}
for name, (est, grid) in cands.items():
    t = time.time()
    pipe = Pipeline([("pre", pre()), ("m", est)])
    gs = GridSearchCV(pipe, grid or {"m": [est]} if not grid else grid, cv=cv, scoring=scoring, n_jobs=2).fit(X_tr, y_tr)
    cvv = gs.best_score_ if which == "clf" else -gs.best_score_
    fitted[name] = gs.best_estimator_
    rows.append(dict(Model=name, CV=round(cvv, 3), En_iyi_ayar=str({k.replace("m__", ""): v for k, v in gs.best_params_.items()}), sn=round(time.time() - t)))
    print(f"{name:26s} CV={cvv:.3f}  ({rows[-1]['sn']} sn)  {rows[-1]['En_iyi_ayar']}", flush=True)
res = pd.DataFrame(rows)
best = res[res.Model != "Baseline"].sort_values("CV", ascending=(which != "clf")).iloc[0].Model
print("\nCV'ye göre sıralama:\n", res.drop(columns="sn").sort_values("CV", ascending=(which != "clf")).to_string(index=False))
print("\nCV'de kazanan:", best)
show = {"Baseline", "Random Forest", "ANN (MLP)", best} | ({"Ridge"} if which == "reg" else set())
print("\n== Test (yalnız CV kazananı ve önceki modeller için) ==")
for n in [m for m in cands if m in show]:
    print(f"{n:26s}", {k: round(v, 3) for k, v in test_metrics(fitted[n]).items()})
res.to_csv(f"outputs/compare_{which}.csv", index=False)
