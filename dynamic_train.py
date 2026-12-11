"""
dynamic_train.py - Dataset-agnostic churn training + prediction backend.

Works with any binary churn CSV (loaded as a DataFrame). Does NOT touch the
original Telco project: custom models are saved under models/custom/ and
results under results/custom/.

Main API (used by dynamic_ui.py):
    suggest_target_columns(df)            -> list[str]
    get_target_labels(df, target_col)     -> list[str]
    suggest_positive_label(df, target_col)-> str | None
    suggest_id_columns(df, target_col)    -> list[str]
    train_models(df, target_col, positive_label, exclude_cols, ...) -> dict
    plot_confusion_matrix(cm, title, labels) -> matplotlib Figure
    save_confusion_matrices(result, out_dir=None) -> list[Path]
    save_model(result, model_name=None, path=None) -> Path
    load_model(path) -> dict (bundle)
    get_model_bundle(result, model_name=None) -> dict (bundle)
    predict_single(bundle, values: dict) -> dict
    predict_bulk(bundle, df) -> DataFrame
    get_missing_features(bundle, df) -> list[str]
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Callable

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pandas.api.types import (is_bool_dtype, is_datetime64_any_dtype,
                              is_numeric_dtype)
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             confusion_matrix, f1_score, precision_score,
                             recall_score)
from sklearn.model_selection import (StratifiedKFold, cross_val_score,
                                     train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

# ----------------------------------------------------------------- paths/config
BASE = Path(__file__).resolve().parent
CUSTOM_MODELS_DIR = BASE / "models" / "custom"      # separate from Telco models/
CUSTOM_RESULTS_DIR = BASE / "results" / "custom"    # separate from Telco results/

MIN_ROWS = 50
MIN_MINORITY = 10            # minimum rows in the smaller class
MAX_CATEGORIES = 50          # categorical columns with more unique values are dropped
MAX_CV_ROWS = 20000          # CV runs on a stratified subsample above this (speed)
NUMERIC_THRESHOLD = 0.9      # share of values that must parse as numbers
MODEL_NAMES = ["Logistic Regression", "Decision Tree",
               "Random Forest", "Gradient Boosting"]


class DatasetValidationError(ValueError):
    """Raised with a user-friendly message when the dataset/config is unsuitable."""


# ------------------------------------------------------------- cleaning helpers
def _to_numeric(s: pd.Series) -> pd.Series:
    """Convert a Series to float; numeric strings parsed, blanks/junk -> NaN."""
    if is_bool_dtype(s):
        return s.astype(float)
    if is_numeric_dtype(s):
        out = pd.to_numeric(s, errors="coerce")
    else:
        def conv(v):
            if isinstance(v, str):
                v = re.sub(r"[,\s$€£%]", "", v)
                return np.nan if v == "" else v
            return v
        out = pd.to_numeric(s.astype("object").map(conv), errors="coerce")
    return out.astype(float).replace([np.inf, -np.inf], np.nan)


def _norm_cat_value(v: Any) -> Any:
    if v is None or (not isinstance(v, str) and pd.isna(v)):
        return np.nan
    if isinstance(v, str):
        v = v.strip()
        return np.nan if v == "" else v
    if isinstance(v, (bool, np.bool_)):
        return str(bool(v))
    if isinstance(v, (float, np.floating)) and float(v).is_integer():
        return str(int(v))
    return str(v)


def _to_category(s: pd.Series) -> pd.Series:
    """Normalise categorical values to strings (NaN kept); 1.0 and 1 both -> '1'."""
    return s.astype("object").map(_norm_cat_value).astype("object")


class FeatureCleaner(BaseEstimator, TransformerMixin):
    """Stateless cleaner inside the pipeline: selects the training columns,
    parses numeric strings, normalises categories, tolerates missing columns."""

    def __init__(self, numeric_cols=None, categorical_cols=None):
        self.numeric_cols = numeric_cols
        self.categorical_cols = categorical_cols

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = pd.DataFrame(X)
        out = pd.DataFrame(index=X.index)
        for c in self.numeric_cols or []:
            out[c] = _to_numeric(X[c]) if c in X.columns else np.nan
        for c in self.categorical_cols or []:
            out[c] = (_to_category(X[c]) if c in X.columns
                      else pd.Series(np.nan, index=X.index, dtype="object"))
        return out


def _looks_numeric(s: pd.Series) -> bool:
    if is_bool_dtype(s):
        return False
    if is_numeric_dtype(s):
        return True
    nn = s.dropna()
    nn = nn[nn.astype(str).str.strip() != ""]
    if nn.empty:
        return False
    return _to_numeric(nn).notna().mean() >= NUMERIC_THRESHOLD


_ID_NAME = re.compile(r"(^id$|_id$|^id_|id$|uuid|guid|^index$|^unnamed)", re.I)


def _name_looks_like_id(name: str) -> bool:
    n = str(name).strip().replace(" ", "")
    return bool(_ID_NAME.search(n)) or n.lower() in {"rownumber", "customerid", "userid"}


# ----------------------------------------------------- suggestion helpers for UI
def suggest_target_columns(df: pd.DataFrame) -> list[str]:
    """Columns with exactly two distinct non-null values, churn-like names first."""
    hints = ("churn", "exited", "attrition", "left", "cancel", "leave", "retain")
    cands = [c for c in df.columns if df[c].dropna().astype(str).str.strip().nunique() == 2]
    return sorted(cands, key=lambda c: (not any(h in str(c).lower() for h in hints),
                                        list(df.columns).index(c)))


def get_target_labels(df: pd.DataFrame, target_col: str) -> list[str]:
    """Distinct non-null target values as strings (most frequent first)."""
    if target_col not in df.columns:
        raise DatasetValidationError(f"Target column '{target_col}' not found in the dataset.")
    s = df[target_col].dropna().astype(str).str.strip()
    return s[s != ""].value_counts().index.tolist()


def suggest_positive_label(df: pd.DataFrame, target_col: str) -> str | None:
    """Guess which label means 'churned' (yes/1/true/churn..., else minority class)."""
    labels = get_target_labels(df, target_col)
    if not labels:
        return None
    for lab in labels:
        if lab.lower() in {"yes", "y", "1", "1.0", "true", "churn", "churned",
                           "exited", "left", "attrited customer", "attrited"}:
            return lab
    return labels[-1]  # least frequent label


def suggest_id_columns(df: pd.DataFrame, target_col: str | None = None) -> list[str]:
    """Columns that look like identifiers (good defaults for the 'exclude' picker)."""
    out = []
    n = len(df)
    for c in df.columns:
        if c == target_col:
            continue
        s = df[c]
        nun = s.nunique(dropna=True)
        ratio = nun / max(n, 1)
        if _name_looks_like_id(c) and ratio > 0.5:
            out.append(c)
        elif (not is_numeric_dtype(s)) and ratio >= 0.9 and nun > MAX_CATEGORIES \
                and not _looks_numeric(s):
            out.append(c)
    return out


# ---------------------------------------------------------------- validation
def _detect_feature_types(X: pd.DataFrame):
    numeric, categorical, dropped = [], [], {}
    n = len(X)
    for c in X.columns:
        s = X[c]
        nun = s.nunique(dropna=True)
        if is_datetime64_any_dtype(s):
            dropped[c] = "datetime column (not supported)"
        elif nun <= 1:
            dropped[c] = "constant or empty column"
        elif _name_looks_like_id(c) and nun >= 0.95 * s.notna().sum():
            dropped[c] = "looks like an ID column"
        elif _looks_numeric(s):
            if _to_numeric(s).nunique(dropna=True) <= 2:
                categorical.append(c)       # binary 0/1 flags behave as categories
            else:
                numeric.append(c)
        else:
            if nun > MAX_CATEGORIES:
                dropped[c] = f"too many unique values ({nun}); likely an ID or free text"
            else:
                categorical.append(c)
    return numeric, categorical, dropped


def validate_dataset(df: pd.DataFrame, target_col: str, positive_label: Any,
                     exclude_cols: list[str] | None = None) -> dict:
    """Validate inputs and return cleaned X, y and detected column types.
    Raises DatasetValidationError with a readable message on any problem."""
    warnings: list[str] = []
    exclude_cols = list(exclude_cols or [])

    if not isinstance(df, pd.DataFrame) or df.empty:
        raise DatasetValidationError("The dataset is empty. Please upload a CSV with data.")
    if df.columns.duplicated().any():
        dup = df.columns[df.columns.duplicated()].tolist()
        raise DatasetValidationError(f"Duplicate column names found: {dup}. Please rename them.")
    if target_col not in df.columns:
        raise DatasetValidationError(f"Target column '{target_col}' was not found in the dataset.")
    bad = [c for c in exclude_cols if c not in df.columns]
    if bad:
        raise DatasetValidationError(f"Excluded columns not found in the dataset: {bad}")
    if positive_label is None or str(positive_label).strip() == "":
        raise DatasetValidationError("Please choose which target value means 'churn' (positive label).")

    target_raw = df[target_col]
    target_str = target_raw.astype(str).str.strip().where(target_raw.notna())
    target_str = target_str.where(target_str != "", np.nan)
    keep = target_str.notna()
    if (~keep).sum():
        warnings.append(f"{int((~keep).sum())} rows with a missing target were removed.")
    if keep.sum() < MIN_ROWS:
        raise DatasetValidationError(
            f"Only {int(keep.sum())} rows have a target value; at least {MIN_ROWS} are required.")

    labels = target_str[keep].unique().tolist()
    if len(labels) != 2:
        shown = labels[:6]
        raise DatasetValidationError(
            f"Target column '{target_col}' must have exactly 2 distinct values, but it has "
            f"{len(labels)} (e.g. {shown}). Choose a binary column such as Yes/No or 1/0.")
    pos = str(positive_label).strip()
    if pos not in labels:
        raise DatasetValidationError(
            f"Positive label '{pos}' is not in target column '{target_col}'. Available: {labels}")
    neg = [l for l in labels if l != pos][0]

    y = (target_str[keep] == pos).astype(int)
    counts = y.value_counts()
    if counts.min() < MIN_MINORITY:
        raise DatasetValidationError(
            f"The smaller class has only {int(counts.min())} rows; at least {MIN_MINORITY} are "
            f"needed for a reliable split and cross-validation.")

    drop_cols = set(exclude_cols) | {target_col}
    X = df.loc[keep].drop(columns=[c for c in drop_cols if c in df.columns]).copy()
    if X.shape[1] == 0:
        raise DatasetValidationError("No feature columns left after excluding columns.")

    numeric, categorical, dropped = _detect_feature_types(X)
    if dropped:
        warnings.append("Automatically ignored columns: " +
                        "; ".join(f"{k} ({v})" for k, v in dropped.items()))
    if not numeric and not categorical:
        raise DatasetValidationError(
            "No usable feature columns remain (all were constant, ID-like or unsupported). "
            "Check your excluded columns.")
    X = X[numeric + categorical]
    return {"X": X, "y": y, "numeric_cols": numeric, "categorical_cols": categorical,
            "dropped_cols": dropped, "warnings": warnings,
            "positive_label": pos, "negative_label": neg}


# ------------------------------------------------------------------ modelling
def _build_models(random_state: int) -> dict:
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "Decision Tree": DecisionTreeClassifier(max_depth=5, class_weight="balanced",
                                                random_state=random_state),
        "Random Forest": RandomForestClassifier(n_estimators=150, class_weight="balanced",
                                                random_state=random_state, n_jobs=1),
        "Gradient Boosting": GradientBoostingClassifier(random_state=random_state),
    }


def _build_pipeline(clf, numeric: list[str], categorical: list[str]) -> Pipeline:
    pre = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                          ("sc", StandardScaler())]), numeric),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="constant", fill_value="Missing")),
                          ("oh", OneHotEncoder(handle_unknown="ignore"))]), categorical),
    ])
    return Pipeline([("clean", FeatureCleaner(numeric, categorical)),
                     ("pre", pre), ("clf", clf)])


def _feature_metadata(X: pd.DataFrame, numeric: list[str], categorical: list[str]) -> dict:
    """Describe features so the UI can generate input widgets dynamically."""
    num_meta = []
    for c in numeric:
        v = _to_numeric(X[c]).dropna()
        is_int = bool(len(v) and (v % 1 == 0).all())
        num_meta.append({
            "name": c, "type": "numeric", "is_integer": is_int,
            "min": float(v.min()), "max": float(v.max()),
            "mean": float(v.mean()), "median": float(v.median()),
            "default": float(v.median()),
        })
    cat_meta = []
    for c in categorical:
        v = _to_category(X[c]).dropna()
        vc = v.value_counts()
        cat_meta.append({
            "name": c, "type": "categorical",
            "options": vc.index.tolist()[:MAX_CATEGORIES],
            "default": vc.index[0] if len(vc) else "",
        })
    return {"numeric": num_meta, "categorical": cat_meta,
            "feature_order": list(numeric) + list(categorical)}


def train_models(df: pd.DataFrame, target_col: str, positive_label: Any,
                 exclude_cols: list[str] | None = None, random_state: int = 42,
                 cv_folds: int = 5,
                 progress_callback: Callable[[int, int, str], None] | None = None) -> dict:
    """Validate, split 80:20 (stratified), train 4 models, evaluate, pick best by CV F1.

    Returns dict with keys: metrics (DataFrame), best_model, pipelines,
    confusion_matrices, feature_metadata, config, warnings, class_labels,
    train_rows, test_rows.
    progress_callback(step, total, message) is optional (for st.progress)."""
    info = validate_dataset(df, target_col, positive_label, exclude_cols)
    X, y = info["X"], info["y"]
    numeric, categorical = info["numeric_cols"], info["categorical_cols"]
    warnings = list(info["warnings"])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=random_state)

    # CV subsample for big datasets (keeps training laptop-friendly)
    if len(X_train) > MAX_CV_ROWS:
        X_cv, _, y_cv, _ = train_test_split(
            X_train, y_train, train_size=MAX_CV_ROWS, stratify=y_train,
            random_state=random_state)
        warnings.append(f"Large dataset: cross-validation used a {MAX_CV_ROWS}-row "
                        f"stratified sample of the training set for speed.")
    else:
        X_cv, y_cv = X_train, y_train
    folds = int(max(2, min(cv_folds, y_cv.value_counts().min())))
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=random_state)

    models = _build_models(random_state)
    total = len(models)
    rows, fitted, cms = [], {}, {}
    for i, (name, clf) in enumerate(models.items(), start=1):
        if progress_callback:
            progress_callback(i - 1, total, f"Training {name}...")
        pipe = _build_pipeline(clf, numeric, categorical)
        cv_f1 = cross_val_score(pipe, X_cv, y_cv, cv=cv, scoring="f1", n_jobs=-1).mean()
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        rows.append({
            "Model": name,
            "CV F1": round(float(cv_f1), 4),
            "Accuracy": round(accuracy_score(y_test, pred), 4),
            "Precision": round(precision_score(y_test, pred, zero_division=0), 4),
            "Recall": round(recall_score(y_test, pred, zero_division=0), 4),
            "F1": round(f1_score(y_test, pred, zero_division=0), 4),
        })
        fitted[name] = pipe
        cms[name] = confusion_matrix(y_test, pred, labels=[0, 1])
        if progress_callback:
            progress_callback(i, total, f"Finished {name}")

    metrics = pd.DataFrame(rows)
    ranked = metrics.sort_values(["CV F1", "F1"], ascending=False).reset_index(drop=True)
    best = ranked.loc[0, "Model"]

    config = {
        "target_col": target_col,
        "positive_label": info["positive_label"],
        "negative_label": info["negative_label"],
        "excluded_cols": list(exclude_cols or []),
        "auto_dropped_cols": info["dropped_cols"],
        "numeric_cols": numeric,
        "categorical_cols": categorical,
        "selection_metric": f"{folds}-fold CV F1",
        "random_state": random_state,
    }
    return {
        "metrics": metrics,
        "best_model": best,
        "pipelines": fitted,
        "confusion_matrices": cms,
        "feature_metadata": _feature_metadata(X, numeric, categorical),
        "config": config,
        "warnings": warnings,
        "class_labels": {"negative": info["negative_label"],
                         "positive": info["positive_label"]},
        "train_rows": len(X_train),
        "test_rows": len(X_test),
    }


# ----------------------------------------------------------------- plotting
def plot_confusion_matrix(cm, title: str, labels: list[str] | None = None):
    """Return a matplotlib Figure for st.pyplot()."""
    labels = labels or ["Negative", "Positive"]
    fig, ax = plt.subplots(figsize=(4, 4))
    ConfusionMatrixDisplay(np.asarray(cm), display_labels=labels).plot(ax=ax, colorbar=False)
    ax.set_title(title)
    fig.tight_layout()
    return fig


def save_confusion_matrices(result: dict, out_dir: str | Path | None = None) -> list[Path]:
    """Save all confusion matrices as PNGs (default: results/custom/confusion_matrices)."""
    out = Path(out_dir) if out_dir else CUSTOM_RESULTS_DIR / "confusion_matrices"
    out.mkdir(parents=True, exist_ok=True)
    lab = [str(result["class_labels"]["negative"]), str(result["class_labels"]["positive"])]
    paths = []
    for name, cm in result["confusion_matrices"].items():
        fig = plot_confusion_matrix(cm, name, lab)
        p = out / f"{name.replace(' ', '_')}.png"
        fig.savefig(p, dpi=120)
        plt.close(fig)
        paths.append(p)
    return paths


# --------------------------------------------------------- save / load / bundle
def get_model_bundle(result: dict, model_name: str | None = None) -> dict:
    """Package one trained pipeline (default: best) with everything needed to predict."""
    name = model_name or result["best_model"]
    if name not in result["pipelines"]:
        raise DatasetValidationError(f"Unknown model '{name}'. Choose from {list(result['pipelines'])}")
    return {
        "model_name": name,
        "pipeline": result["pipelines"][name],
        "feature_metadata": result["feature_metadata"],
        "config": result["config"],
        "class_labels": result["class_labels"],
        "metrics": result["metrics"].to_dict("records"),
        "is_best": name == result["best_model"],
    }


def save_model(result: dict, model_name: str | None = None,
               path: str | Path | None = None) -> Path:
    """Save a model bundle with Joblib (default: models/custom/custom_model.joblib).
    Refuses to overwrite the original Telco model file."""
    path = Path(path) if path else CUSTOM_MODELS_DIR / "custom_model.joblib"
    if path.name == "best_model.joblib":
        raise DatasetValidationError(
            "best_model.joblib is reserved for the original Telco model. Use another file name.")
    path.parent.mkdir(parents=True, exist_ok=True)
    bundle = get_model_bundle(result, model_name)
    joblib.dump(bundle, path)
    meta = {k: bundle[k] for k in ("model_name", "config", "class_labels", "metrics", "is_best")}
    with open(path.with_suffix(".json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, default=str)
    return path


def load_model(path: str | Path | None = None) -> dict:
    """Load a bundle saved by save_model()."""
    path = Path(path) if path else CUSTOM_MODELS_DIR / "custom_model.joblib"
    if not path.exists():
        raise FileNotFoundError(f"No custom model found at {path}. Train and save one first.")
    bundle = joblib.load(path)
    if not isinstance(bundle, dict) or "pipeline" not in bundle or "feature_metadata" not in bundle:
        raise DatasetValidationError("This file is not a custom model bundle from dynamic_train.py.")
    return bundle


# ----------------------------------------------------------------- prediction
def _risk_level(p: float) -> str:
    return "Low" if p < 0.33 else ("Medium" if p < 0.66 else "High")


def _label_for(bundle: dict, positive: bool) -> str:
    return str(bundle["class_labels"]["positive" if positive else "negative"])


def predict_single(bundle: dict, values: dict) -> dict:
    """Predict one customer from {feature: value}. Unseen categories and missing
    values are handled by the pipeline."""
    feats = bundle["feature_metadata"]["feature_order"]
    row = pd.DataFrame([{f: values.get(f, np.nan) for f in feats}], columns=feats)
    prob = float(bundle["pipeline"].predict_proba(row)[0, 1])
    pos = prob >= 0.5
    return {
        "prediction": _label_for(bundle, pos),
        "will_churn": bool(pos),
        "churn_probability": prob,
        "risk_level": _risk_level(prob),
        "model_name": bundle["model_name"],
    }


def get_missing_features(bundle: dict, df: pd.DataFrame) -> list[str]:
    """Feature columns the model expects that are absent from df."""
    return [f for f in bundle["feature_metadata"]["feature_order"] if f not in df.columns]


def predict_bulk(bundle: dict, df: pd.DataFrame) -> pd.DataFrame:
    """Predict many customers. Returns a copy of df plus Churn_Prediction,
    Churn_Probability and Risk_Level columns. Missing feature columns are
    imputed (use get_missing_features() to warn the user first)."""
    if not isinstance(df, pd.DataFrame) or df.empty:
        raise DatasetValidationError("The uploaded file is empty.")
    feats = bundle["feature_metadata"]["feature_order"]
    missing = get_missing_features(bundle, df)
    if len(missing) == len(feats):
        raise DatasetValidationError(
            "None of the model's feature columns were found in this file. "
            f"Expected columns like: {feats[:8]}")
    prob = bundle["pipeline"].predict_proba(df.reindex(columns=feats))[:, 1]
    out = df.copy()
    out["Churn_Prediction"] = np.where(prob >= 0.5, _label_for(bundle, True),
                                       _label_for(bundle, False))
    out["Churn_Probability"] = np.round(prob, 4)
    out["Risk_Level"] = [_risk_level(p) for p in prob]
    return out
