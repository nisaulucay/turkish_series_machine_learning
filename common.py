"""Ortak veri hazırlama ve ön işleme (BMM4111 Dönem Ödevi).
Kaynak veri: IMDb'den derlenmiş "Turkish TV Series" (Kaggle, Emre Okcular)."""
import os
import numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

SEED = 42
DATA = next((p for p in ["data/turkish_tvseries.csv", "turkish_tvseries.csv"] if os.path.exists(p)), "data/turkish_tvseries.csv")


def load_clean():
    """Satır bazlı (öğrenilen parametre içermeyen) temizlik kuralları.
    Bu adımlar veriden istatistik öğrenmez, bu yüzden bölmeden önce yapılması sızıntı yaratmaz."""
    df = pd.read_csv(DATA, low_memory=False)
    df = df.drop_duplicates(subset="imdbID").reset_index(drop=True)
    out = pd.DataFrame(index=df.index)
    out["year"] = df["year"]
    out["runtimes"] = df["runtimes"].where(df["runtimes"].between(5, 300))      # geçersiz süreler -> eksik
    out["seasons"] = df["number of seasons"]
    out["episodes"] = df["number of episodes"].replace(0, np.nan)                # 0 bölüm = bilinmiyor
    out["n_cast"] = df["cast"].fillna("").apply(lambda s: len([x for x in s.split(",") if x.strip()]))
    out["language"] = df["languages"].fillna("Bilinmiyor").str.split(",").str[0].str.strip()
    out["color"] = df["color info"].fillna("Bilinmiyor").str.split("::").str[0].str.strip()
    out["company"] = df["production companies"].fillna("Bilinmiyor").str.split(",").str[0].str.strip()
    out["votes"] = df["votes"]
    out["rating"] = df["rating"]
    # Hedef: tür listesinde "Drama" var mı? (IMDb tür listeleri alfabetik sıralı olduğu için "ilk tür" anlamsız)
    lst = df["genres"].fillna("").apply(lambda t: [x.strip() for x in t.split(",") if x.strip()])
    has = df["genres"].notna()
    out["drama"] = np.where(has, lst.apply(lambda l: int("Drama" in l)), np.nan)
    out["documentary"] = np.where(has, lst.apply(lambda l: int("Documentary" in l)), np.nan)   # yalnız kümeleme yorumu için
    return out


NUM = ["year", "runtimes", "seasons", "episodes", "n_cast"]
LOGNUM = ["runtimes", "episodes"]          # çarpık dağılımlar -> log1p
CAT = ["language", "color", "company"]


def make_preprocessor(num=NUM, cat=CAT, lognum=LOGNUM, extra_num=()):
    """Tüm 'öğrenilen' adımlar (medyan, ortalama, kategori listesi) Pipeline içinde;
    fit sadece eğitim verisinde yapılır."""
    log = lambda x: np.log1p(x)
    num_all = list(num) + list(extra_num)
    lognum_all = [c for c in lognum if c in num_all] + [c for c in extra_num if c == "votes"]
    plain = [c for c in num_all if c not in lognum_all]
    tr = []
    if plain:
        tr.append(("num", Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)),
                                    ("sc", StandardScaler())]), plain))
    if lognum_all:
        tr.append(("lognum", Pipeline([("log", FunctionTransformer(log, feature_names_out="one-to-one")),
                                       ("imp", SimpleImputer(strategy="median", add_indicator=True)),
                                       ("sc", StandardScaler())]), lognum_all))
    if cat:
        tr.append(("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=20,
                                        sparse_output=False), list(cat)))
    return ColumnTransformer(tr)
