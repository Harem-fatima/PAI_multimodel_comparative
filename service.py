"""The only file the frontend talks to. It trains once, saves and predicts."""
import os

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split

from main import get_datasets
from src.model_benchmark import ModelBenchmark

FOLDER = os.path.dirname(os.path.abspath(__file__))
MODEL_FOLDER = os.path.join(FOLDER, "saved_models")
NAMES = ["intrusion", "phishing", "android"]


def saved_path(name):
    return os.path.join(MODEL_FOLDER, name + ".joblib")


def train_and_save(name):
    """Runs the same steps as main.py and saves everything in one file."""
    for manager in get_datasets():
        if manager.name == name:
            break

    manager.load()
    manager.clean()
    data = manager.data
    top = manager.top_features()
    outliers = manager.count_outliers().head(10)
    split = manager.split_and_preprocess()

    benchmark = ModelBenchmark(split, len(manager.class_names))
    results = benchmark.run()

    # Same split as in training, but with the original values (for samples)
    x = data.drop(columns=manager.target)
    y = data[manager.target]
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=42, stratify=y)

    samples = []
    for number in range(len(manager.class_names)):
        rows = x_test[y_test == number]
        rows = rows.sample(n=min(3, len(rows)), random_state=42).copy()
        rows["actual_class"] = number
        samples.append(rows)

    # Extra numbers for the website: AUC for every model, ROC curve points (two classes only)
    auc = {}
    roc = {}
    for model_name in benchmark.models:
        model, scaled = benchmark.models[model_name]
        if scaled:
            x_check = split["x_test_scaled"]
        else:
            x_check = split["x_test"]
        probabilities = model.predict_proba(x_check)
        if len(manager.class_names) == 2:
            auc[model_name] = roc_auc_score(split["y_test"], probabilities[:, 1])
            fpr, tpr, _ = roc_curve(split["y_test"], probabilities[:, 1])
            grid = np.linspace(0, 1, 101)
            roc[model_name] = (grid, np.interp(grid, fpr, tpr))
        else:
            auc[model_name] = roc_auc_score(split["y_test"], probabilities, multi_class="ovr",
                                            average="macro")

    preview = data.sample(n=8, random_state=1).copy()
    preview[manager.target] = preview[manager.target].map(dict(enumerate(manager.class_names)))

    bundle = {
        "auc": auc,
        "roc": roc,
        "preview": preview,
        "train_rows": len(y_train),
        "feature_names": split["feature_names"],
        "version": sklearn.__version__,
        "class_names": manager.class_names,
        "target": manager.target,
        "info": manager.info,
        "results": results,
        "matrices": benchmark.matrices,
        "depth": benchmark.depth_check(),
        "importance": benchmark.feature_importance(),
        "outliers": outliers,
        "correlation": data[top + [manager.target]].corr(),
        "explore": data[top + [manager.target]],
        "samples": pd.concat(samples, ignore_index=True),
        "typical": x_train.groupby(y_train).median(),
        "test_rows": len(y_test),
        "models": benchmark.models,
    }

    manager.data = None  # the saved manager only needs its preprocessing
    bundle["manager"] = manager

    os.makedirs(MODEL_FOLDER, exist_ok=True)
    joblib.dump(bundle, saved_path(name), compress=3)
    return bundle


def load(name):
    """Loads saved models. Trains again only if they are missing or unusable."""
    if os.path.exists(saved_path(name)):
        try:
            bundle = joblib.load(saved_path(name))
            if bundle["version"] == sklearn.__version__:
                return bundle
        except Exception as error:
            print("Saved model could not be opened, training again:", error)
    return train_and_save(name)


def prepare(bundle, rows):
    """Checks new rows and cleans them the same way as the training data."""
    manager = bundle["manager"]
    rows = rows.copy()
    rows.columns = rows.columns.astype(str).str.strip()

    if len(rows) == 0:
        raise ValueError("The file has no rows.")

    missing = []
    for column in manager.raw_features:
        if column not in rows.columns:
            missing.append(column)
    if len(missing) > 0:
        raise ValueError(str(len(missing)) + " columns are missing, for example: "
                         + ", ".join(missing[:5]))

    x = rows[manager.raw_features].apply(pd.to_numeric, errors="coerce")
    x = x.replace([np.inf, -np.inf], np.nan)

    if x.isnull().all(axis=1).any():
        raise ValueError("At least one row has no numeric values at all.")
    return x


def predict(bundle, model_name, rows):
    """Returns predicted class numbers and probabilities for the rows."""
    manager = bundle["manager"]
    model, scaled = bundle["models"][model_name]

    x = manager.fill_and_encode(prepare(bundle, rows))
    if scaled:
        x = manager.scaler.transform(x)
    else:
        x = x.values

    numbers = model.predict(x)

    probabilities = None
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(x)

    return numbers, probabilities
