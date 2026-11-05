"""Benchmark and train the public-data crop selection model.

Run from the repository root: python ml/train_selection.py
Model choice uses only the fit partition. Calibration and final testing remain
separate. These scores describe the augmented source, not farm performance.
"""

import hashlib
import json
from math import ceil
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score, log_loss, top_k_accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/raw/figshare_crop_recommendation_26308696.csv"
ARTIFACT = ROOT / "ml/models/selection_model.joblib"
REPORT = ROOT / "reports/selection_evaluation.json"
FEATURES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
SOURCE = "https://figshare.com/articles/dataset/Crop_Recommendation_dataset/26308696"
EXPECTED_MD5 = "5e743dd4cf49f84d23a904cd51c9b5b8"
ALPHA = 0.05


def candidate_models():
    # Fixed, small candidate set. Avoid searching the independent final test.
    return {
        "random_forest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=2, max_features="sqrt",
            random_state=42, n_jobs=-1,
        ),
        "extra_trees": ExtraTreesClassifier(
            n_estimators=400, min_samples_leaf=2, max_features="sqrt",
            random_state=42, n_jobs=-1,
        ),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            max_iter=150, l2_regularization=1, random_state=42,
        ),
        "rbf_svc": make_pipeline(
            StandardScaler(), SVC(C=10, gamma="scale", probability=True, random_state=42)
        ),
        "logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=10)),
    }


def wilson_interval(correct, total):
    z = 1.96
    p = correct / total
    denominator = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denominator
    margin = z * np.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return [round(float(center - margin), 4), round(float(center + margin), 4)]


def conformal_threshold(probabilities, true_labels, classes, alpha=ALPHA):
    class_indices = {name: index for index, name in enumerate(classes)}
    true_probabilities = probabilities[
        np.arange(len(true_labels)), [class_indices[name] for name in true_labels]
    ]
    nonconformity = np.sort(1 - true_probabilities)
    index = min(ceil((len(nonconformity) + 1) * (1 - alpha)), len(nonconformity)) - 1
    return float(nonconformity[index])


def main():
    raw = DATA.read_bytes()
    digest = hashlib.md5(raw).hexdigest()
    if digest != EXPECTED_MD5:
        raise ValueError("Source CSV checksum changed; inspect it before training.")
    data = pd.read_csv(DATA)
    if list(data.columns) != FEATURES + ["label"]:
        raise ValueError("Unexpected source dataset schema.")
    if data.isna().any().any() or data.duplicated().any():
        raise ValueError("Missing values or duplicate rows require review.")
    if not np.isfinite(data[FEATURES].to_numpy(dtype=float)).all():
        raise ValueError("Non-finite numeric input found.")

    development, test = train_test_split(
        data, test_size=0.15, random_state=42, stratify=data["label"]
    )
    fit, calibration = train_test_split(
        development, test_size=0.15 / 0.85, random_state=43,
        stratify=development["label"],
    )
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=17)
    models = candidate_models()
    benchmark = {}
    ranking_scores = {}
    for name, estimator in models.items():
        scores = cross_validate(
            estimator, fit[FEATURES], fit["label"], cv=folds,
            scoring={"macro_f1": "f1_macro", "accuracy": "accuracy", "log_loss": "neg_log_loss"},
            n_jobs=1,
        )
        ranking_scores[name] = (
            float(scores["test_macro_f1"].mean()),
            float(scores["test_log_loss"].mean()),
        )
        benchmark[name] = {
            "macro_f1_mean": round(float(scores["test_macro_f1"].mean()), 4),
            "macro_f1_std": round(float(scores["test_macro_f1"].std()), 4),
            "accuracy_mean": round(float(scores["test_accuracy"].mean()), 4),
            "log_loss_mean": round(float(-scores["test_log_loss"].mean()), 4),
        }
    selected_name = max(ranking_scores, key=lambda name: ranking_scores[name])
    model = models[selected_name].fit(fit[FEATURES], fit["label"])
    classes = np.asarray(model.classes_)
    calibration_probabilities = model.predict_proba(calibration[FEATURES])
    threshold = conformal_threshold(
        calibration_probabilities, calibration["label"].to_numpy(), classes
    )
    test_probabilities = model.predict_proba(test[FEATURES])
    predictions = classes[np.argmax(test_probabilities, axis=1)]
    test_sets = 1 - test_probabilities <= threshold + 1e-12
    class_index = {name: index for index, name in enumerate(classes)}
    true_indices = np.asarray([class_index[name] for name in test["label"]])
    set_sizes = test_sets.sum(axis=1)

    scaler = StandardScaler().fit(fit[FEATURES])
    scaled_fit = scaler.transform(fit[FEATURES])
    neighbors = NearestNeighbors(n_neighbors=2).fit(scaled_fit)
    leave_one_out = neighbors.kneighbors(scaled_fit)[0][:, 1]
    proximity_limit = float(np.quantile(leave_one_out, 0.995))
    test_distances = neighbors.kneighbors(
        scaler.transform(test[FEATURES]), n_neighbors=1
    )[0][:, 0]
    supported = test_distances <= proximity_limit
    if not supported.any():
        raise ValueError("Support check rejected every final test row")

    class_report = classification_report(test["label"], predictions, output_dict=True, zero_division=0)
    metrics = {
        "accuracy": round(float(accuracy_score(test["label"], predictions)), 4),
        "macro_f1": round(float(f1_score(test["label"], predictions, average="macro")), 4),
        "top_3_accuracy": round(float(top_k_accuracy_score(
            test["label"], test_probabilities, k=3, labels=classes
        )), 4),
        "log_loss": round(float(log_loss(test["label"], test_probabilities, labels=classes)), 4),
    }
    identity = hashlib.sha256()
    identity.update(raw)
    identity.update(Path(__file__).read_bytes())
    identity.update(sklearn.__version__.encode("utf-8"))
    identity.update(np.asarray(model.predict_proba(data[FEATURES]), dtype="<f8").tobytes())
    identity.update(np.asarray([threshold, proximity_limit], dtype="<f8").tobytes())
    model_version = "selection-" + identity.hexdigest()[:12]
    report = {
        "title": "Crop Selection System — public dataset benchmark",
        "model_version": model_version,
        "source": SOURCE,
        "source_md5": digest,
        "source_sha256": hashlib.sha256(raw).hexdigest(),
        "license": "CC BY 4.0",
        "rows": len(data),
        "classes": len(classes),
        "fit_rows": len(fit),
        "calibration_rows": len(calibration),
        "test_rows": len(test),
        "split": "70% fit / 15% calibration / 15% untouched test; stratified, seeds 42 and 43",
        "features": FEATURES,
        "scikit_learn_version": sklearn.__version__,
        "model_selection": {
            "criterion": "Highest five-fold macro F1 on fit rows; log loss breaks ties",
            "five_fold_cv_seed": 17,
            "candidates": benchmark,
            "selected": selected_name,
        },
        "model": selected_name,
        "metrics": metrics,
        "accuracy_wilson_95": wilson_interval(int((predictions == test["label"]).sum()), len(test)),
        "per_class_f1": {
            crop: round(float(class_report[crop]["f1-score"]), 4) for crop in classes
        },
        "prediction_set": {
            "method": "Split conformal, nonconformity = 1 - true-class model score",
            "calibration_rows": len(calibration),
            "nominal_marginal_coverage": 1 - ALPHA,
            "threshold": round(threshold, 6),
            "test_marginal_coverage": round(float(test_sets[np.arange(len(test)), true_indices].mean()), 4),
            "test_mean_set_size": round(float(set_sizes.mean()), 4),
            "test_singleton_fraction": round(float((set_sizes == 1).mean()), 4),
            "test_empty_fraction": round(float((set_sizes == 0).mean()), 4),
            "test_accuracy_on_nonempty": round(float(accuracy_score(
                test["label"][set_sizes > 0], predictions[set_sizes > 0]
            )), 4),
            "test_error_count_deferred": int(((predictions != test["label"]) & (set_sizes == 0)).sum()),
            "scope": "Coverage assumes future examples exchangeable with the augmented source. It does not transfer to real farms or guarantee coverage for each crop or region.",
        },
        "profile_support_check": {
            "method": "Euclidean distance to nearest fit profile after fit-only standardization",
            "threshold": round(proximity_limit, 4),
            "threshold_basis": "99.5th percentile of fit leave-one-out nearest-neighbor distances",
            "holdout_coverage": round(float(supported.mean()), 4),
            "holdout_supported_rows": int(supported.sum()),
            "holdout_accuracy_on_supported": round(float(accuracy_score(test["label"][supported], predictions[supported])), 4),
            "caveat": "This flags unusual combinations in the augmented source; it does not establish agronomic suitability.",
        },
        "limitations": [
            "The publisher describes this dataset as augmented; individual field measurements and harvest outcomes are not independently verified.",
            "Cross-validation and the untouched test are from the same curated source; neither establishes performance across farms, regions or seasons.",
            "Conformal set coverage applies only under exchangeability with this source and is marginal, not per-crop or farm-specific.",
            "Class scores are uncalibrated ranking values, not probabilities of crop success or yield.",
            "N, P and K units and the rainfall accumulation period are unspecified by the publisher.",
        ],
    }
    artifact = {
        "schema_version": 2,
        "version": model_version,
        "model": model,
        "features": FEATURES,
        "source": SOURCE,
        "source_md5": digest,
        "source_sha256": report["source_sha256"],
        "report": report,
        "quantiles": {
            feature: [float(fit[feature].quantile(0.01)), float(fit[feature].quantile(0.99))]
            for feature in FEATURES
        },
        "bounds": {
            feature: [float(fit[feature].min()), float(fit[feature].max())]
            for feature in FEATURES
        },
        "crop_profiles": {
            crop: {
                feature: [
                    round(float(values[feature].quantile(0.10)), 3),
                    round(float(values[feature].median()), 3),
                    round(float(values[feature].quantile(0.90)), 3),
                ]
                for feature in FEATURES
            }
            for crop, values in fit.groupby("label")
        },
        "profile_support": {
            "mean": scaler.mean_.tolist(),
            "scale": scaler.scale_.tolist(),
            "training_vectors": scaled_fit.astype(np.float32),
            "threshold": proximity_limit,
        },
        "prediction_set": {"alpha": ALPHA, "threshold": threshold},
    }
    ARTIFACT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, ARTIFACT, compress=3)
    REPORT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
