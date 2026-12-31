"""Dataset registry and resampling design for the larger study.

Design (approved): every dataset is capped at CAP = 500 points (stratified subsample with a fixed seed, so the dataset
definition does not change between repetitions), then evaluated with repeated stratified 10-fold cross-validation,
2 repetitions = 20 resamples.  Preprocessing (standardise, PCA to at most 4 components, min-max to [0, pi]) is fitted
on the training part of each resample only.

Datasets
  offline (scikit-learn): moons, circles, breast_cancer, iris, wine, digits38, digits17, digits49
  download (OpenML by numeric id, with a shape check; a failed download or a shape mismatch skips the dataset):
    ionosphere, sonar, banknote, pima, blood, haberman, ilpd, spambase
  The shape check protects against a wrong id.  Downloads are cached in ./data_cache.  If OpenML is not reachable,
  put <name>.csv (numeric feature columns, last column = class label, with header) into a folder and pass --csv-dir.
  (OpenML 'wdbc' is not used: it is the same data as scikit-learn's breast cancer.)
"""
from __future__ import annotations
import sys, pathlib; sys.path.append(str(pathlib.Path(__file__).resolve().parents[1])); import folders  # finds the scripts in the other folders

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn import datasets
from sklearn.decomposition import PCA
from sklearn.model_selection import RepeatedStratifiedKFold, train_test_split
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, StandardScaler

BASE_SEED = 2026
CAP = 500
OFFLINE = ["moons", "circles", "breast_cancer", "iris", "wine", "digits38", "digits17", "digits49"]
# name: (OpenML data id, expected n_samples, expected n_features)
OPENML = {
    "ionosphere": (59, 351, 34),
    "sonar": (40, 208, 60),
    "banknote": (1462, 1372, 4),
    "pima": (37, 768, 8),
    "blood": (1464, 748, 4),
    "haberman": (43, 306, 3),
    "ilpd": (1480, 583, 10),
    "spambase": (44, 4601, 57),
}
ALL_DATASETS = OFFLINE + list(OPENML)
# Non-tabular data sources, added for the data-type check (not part of ALL_DATASETS, so earlier runs are unchanged).
#   pneumonia, breast_us : MedMNIST v2 medical images, 28 x 28 pixels, all official splits pooled
#                          (PneumoniaMNIST: chest X-rays, normal vs pneumonia, 5856 images;
#                           BreastMNIST: breast ultrasound, malignant vs normal/benign, 780 images);
#                          downloaded with the medmnist package (pip install medmnist) and cached.
#   ecg200, forda        : UCR time-series classification archive, train + test splits pooled
#                          (ECG200: 200 heartbeats x 96 time points; FordA: 4921 engine-noise recordings x 500 points),
#                          downloaded as .ts files from the sktime/tsc-datasets copy on Hugging Face and cached.
#   fashion_coat_shirt, wafer remain available but are not used.
UCR_TS = {"ecg200": ("ECG200", 200, 96), "forda": ("FordA", 4921, 500), "wafer": ("Wafer", 7164, 152)}
UCR_URL = "https://huggingface.co/datasets/sktime/tsc-datasets/resolve/main/{n}/{n}_{part}.ts"
MEDMNIST = {"pneumonia": ("pneumoniamnist", 5856), "breast_us": ("breastmnist", 780)}
MODALITY_DATASETS = ["pneumonia", "breast_us", "ecg200", "forda"]


class DatasetSkip(Exception):
    pass


def _lift(X2):
    x1, x2 = X2[:, 0], X2[:, 1]
    return np.column_stack([x1, x2, x1 * x2, x1 ** 2 - x2 ** 2])


def _digits_pair(a, b):
    X, y = datasets.load_digits(return_X_y=True)
    m = (y == a) | (y == b)
    return X[m], (y[m] == b).astype(int)


def _openml(name, cache, csv_dir):
    if csv_dir and (Path(csv_dir) / f"{name}.csv").exists():

        df = pd.read_csv(Path(csv_dir) / f"{name}.csv")
        return df.iloc[:, :-1].select_dtypes("number").to_numpy(float), LabelEncoder().fit_transform(df.iloc[:, -1])
    did, n_exp, d_exp = OPENML[name]
    try:
        d = datasets.fetch_openml(data_id=did, as_frame=True, data_home=cache, parser="auto")
    except Exception as e:  # network, id, parser
        raise DatasetSkip(f"download failed ({type(e).__name__}: {str(e)[:80]})")
    X = d.data.copy()
    for c in X.columns:  # nominal feature columns (e.g. gender, year coded as category) -> integer codes
        if not pd.api.types.is_numeric_dtype(X[c]):
            X[c] = X[c].astype("category").cat.codes.astype(float)
    if X.shape != (n_exp, d_exp):
        raise DatasetSkip(f"shape {X.shape} does not match expected {(n_exp, d_exp)} - wrong id? skipped")
    if X.isna().any().any():
        raise DatasetSkip("missing values - skipped")
    return X.to_numpy(float), LabelEncoder().fit_transform(d.target.astype(str))


def parse_ts(text):
    """Parse a univariate sktime/UCR .ts file: header lines start with '@' or '#', data lines are
    'v1,v2,...,vT:label'.  Returns X (n x T) and the label strings."""
    X, y, data = [], [], False
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.lower().startswith("@data"):
            data = True
            continue
        if line.startswith("@") or not data:
            continue
        series, label = line.rsplit(":", 1)
        X.append([float(v) for v in series.split(",")])
        y.append(label.strip())
    return np.asarray(X, float), np.asarray(y)


def _ucr(name, cache):
    import urllib.request
    n, n_exp, t_exp = UCR_TS[name]
    folder = Path(cache) / "ucr"
    folder.mkdir(parents=True, exist_ok=True)
    Xs, ys = [], []
    for part in ("TRAIN", "TEST"):
        f = folder / f"{n}_{part}.ts"
        if not f.exists():
            try:
                with urllib.request.urlopen(UCR_URL.format(n=n, part=part), timeout=120) as r:
                    f.write_bytes(r.read())
            except Exception as e:
                raise DatasetSkip(f"download failed ({type(e).__name__}: {str(e)[:80]})")
        X, y = parse_ts(f.read_text(encoding="utf-8", errors="replace"))
        Xs.append(X)
        ys.append(y)
    X, y = np.vstack(Xs), np.concatenate(ys)
    if X.shape != (n_exp, t_exp):
        raise DatasetSkip(f"shape {X.shape} does not match expected {(n_exp, t_exp)} - skipped")
    return X, LabelEncoder().fit_transform(y)


def _medmnist(name, cache):
    flag, n_exp = MEDMNIST[name]
    folder = Path(cache) / "medmnist"
    folder.mkdir(parents=True, exist_ok=True)
    f = folder / f"{flag}.npz"
    if not f.exists():
        try:
            import urllib.request
            from medmnist import INFO
            with urllib.request.urlopen(INFO[flag]["url"], timeout=300) as r:
                f.write_bytes(r.read())
        except Exception as e:
            raise DatasetSkip(f"download failed ({type(e).__name__}: {str(e)[:80]})")
    d = np.load(f)
    X = np.vstack([d[f"{k}_images"].reshape(len(d[f"{k}_images"]), -1) for k in ("train", "val", "test")]).astype(float)
    y = np.concatenate([d[f"{k}_labels"].ravel() for k in ("train", "val", "test")]).astype(int)
    if X.shape != (n_exp, 784):
        raise DatasetSkip(f"shape {X.shape} does not match expected {(n_exp, 784)} - skipped")
    return X, LabelEncoder().fit_transform(y)


def _fashion(cache):
    try:
        d = datasets.fetch_openml(data_id=40996, as_frame=False, data_home=cache, parser="auto")
    except Exception as e:
        raise DatasetSkip(f"download failed ({type(e).__name__}: {str(e)[:80]})")
    X, y = np.asarray(d.data, float), np.asarray(d.target).astype(str)
    if X.shape != (70000, 784):
        raise DatasetSkip(f"shape {X.shape} does not match expected (70000, 784) - wrong id? skipped")
    m = (y == "4") | (y == "6")
    return X[m], (y[m] == "6").astype(int)


def load_full(name, cap=CAP, cache="data_cache", csv_dir=None, subsample_seed=None):
    """Return X (raw features), y (int labels), info dict.  Raises DatasetSkip.
    subsample_seed: seed of the stratified subsample to `cap` points (default BASE_SEED, as in the paper)."""
    if name == "moons":
        X, y = datasets.make_moons(n_samples=cap, noise=0.15, random_state=BASE_SEED)
        X = _lift(X)
    elif name == "circles":
        X, y = datasets.make_circles(n_samples=cap, noise=0.1, factor=0.5, random_state=BASE_SEED)
        X = _lift(X)
    elif name == "breast_cancer":
        X, y = datasets.load_breast_cancer(return_X_y=True)
    elif name == "iris":
        X, y = datasets.load_iris(return_X_y=True)
    elif name == "wine":
        X, y = datasets.load_wine(return_X_y=True)
    elif name == "digits38":
        X, y = _digits_pair(3, 8)
    elif name == "digits17":
        X, y = _digits_pair(1, 7)
    elif name == "digits49":
        X, y = _digits_pair(4, 9)
    elif name in OPENML:
        X, y = _openml(name, cache, csv_dir)
    elif name == "fashion_coat_shirt":
        X, y = _fashion(cache)
    elif name in MEDMNIST:
        X, y = _medmnist(name, cache)
    elif name in UCR_TS:
        X, y = _ucr(name, cache)
    else:
        raise DatasetSkip("unknown dataset name")
    n_full = len(y)
    if len(y) > cap:
        X, _, y, _ = train_test_split(X, y, train_size=cap, stratify=y,
                                      random_state=BASE_SEED if subsample_seed is None else subsample_seed)
    info = dict(dataset=name, n_full=n_full, n_used=len(y), n_features=X.shape[1], n_classes=int(len(np.unique(y))),
                majority_share=float(np.bincount(y).max() / len(y)))
    return np.asarray(X, float), np.asarray(y, int), info


def resamples(y, folds=10, repeats=2, seed=BASE_SEED):
    """List of (train_idx, test_idx): repeated stratified k-fold."""
    rskf = RepeatedStratifiedKFold(n_splits=folds, n_repeats=repeats, random_state=seed)
    return list(rskf.split(np.zeros(len(y)), y))


def preprocess(Xtr, Xte, n_max=4, seed=BASE_SEED, upper=np.pi):
    """Standardise, PCA to at most n_max components (only if more features), min-max to [0, upper]; train-fit only."""
    sc = StandardScaler().fit(Xtr)
    Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)
    if Xtr.shape[1] > n_max:
        p = PCA(n_components=n_max, random_state=seed).fit(Xtr)
        Xtr, Xte = p.transform(Xtr), p.transform(Xte)
    mm = MinMaxScaler(feature_range=(0.0, upper)).fit(Xtr)
    return mm.transform(Xtr), mm.transform(Xte)
