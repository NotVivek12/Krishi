"""Inference boundary for the public-data crop selection model."""

import threading
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from django.conf import settings

from .model_service import ModelArtifactError


FEATURES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
PUBLIC_NAMES = {
    "N": "nitrogen", "P": "phosphorus", "K": "potassium",
    "temperature": "temperature", "humidity": "humidity",
    "ph": "soil_ph", "rainfall": "rainfall",
}
CROP_DISPLAY = {
    "blackgram": "Black gram", "chickpea": "Chickpea",
    "kidneybeans": "Kidney beans", "mothbeans": "Moth beans",
    "mungbean": "Mung bean", "pigeonpeas": "Pigeon peas",
    "pomegranate": "Pomegranate", "watermelon": "Watermelon",
    "muskmelon": "Muskmelon", "coconut": "Coconut",
}


def crop_display_name(crop):
    return CROP_DISPLAY.get(crop, crop.replace("_", " ").title())


class SelectionService:
    def __init__(self, artifact_path):
        self.artifact_path = Path(artifact_path)
        self._artifact = None
        self._lock = threading.RLock()

    def _load(self):
        if self._artifact is not None:
            return self._artifact
        with self._lock:
            if self._artifact is not None:
                return self._artifact
            if not self.artifact_path.is_file():
                raise ModelArtifactError("Crop selection model artifact is missing.")
            try:
                artifact = joblib.load(self.artifact_path)
                if artifact["schema_version"] != 2:
                    raise ValueError("Unexpected selection artifact schema")
                if (not isinstance(artifact["version"], str)
                        or not artifact["version"].startswith("selection-")
                        or artifact["version"] != artifact["report"]["model_version"]):
                    raise ValueError("Invalid selection model version")
                if artifact["features"] != FEATURES:
                    raise ValueError("Unexpected model feature order")
                if list(artifact["model"].feature_names_in_) != FEATURES:
                    raise ValueError("Model feature order mismatch")
                if len(artifact["model"].classes_) < 2:
                    raise ValueError("Model has too few classes")
                if set(artifact["crop_profiles"]) != set(artifact["model"].classes_):
                    raise ValueError("Crop profile classes do not match model")
                prediction_set = artifact["prediction_set"]
                if (not 0 < prediction_set["alpha"] < 1
                        or not np.isfinite(prediction_set["threshold"])
                        or not 0 <= prediction_set["threshold"] <= 1):
                    raise ValueError("Invalid prediction set calibration")
                for feature in FEATURES:
                    low, high = artifact["bounds"][feature]
                    q_low, q_high = artifact["quantiles"][feature]
                    if not all(np.isfinite(v) for v in (low, q_low, q_high, high)):
                        raise ValueError("Non-finite model reference range")
                    if not low <= q_low <= q_high <= high:
                        raise ValueError("Invalid model reference range")
                for crop in artifact["model"].classes_:
                    for feature in FEATURES:
                        profile = artifact["crop_profiles"][crop][feature]
                        if len(profile) != 3 or not all(np.isfinite(v) for v in profile):
                            raise ValueError("Invalid crop profile")
                        if profile != sorted(profile):
                            raise ValueError("Unordered crop profile")
                probe_crop = artifact["model"].classes_[0]
                probe = pd.DataFrame([{
                    feature: artifact["crop_profiles"][probe_crop][feature][1]
                    for feature in FEATURES
                }], columns=FEATURES)
                probabilities = np.asarray(artifact["model"].predict_proba(probe))
                if (probabilities.shape != (1, len(artifact["model"].classes_))
                        or not np.isfinite(probabilities).all()
                        or (probabilities < 0).any()
                        or not np.isclose(probabilities.sum(), 1, atol=1e-5)):
                    raise ValueError("Invalid model probability output")
                support = artifact["profile_support"]
                mean = np.asarray(support["mean"], dtype=float)
                scale = np.asarray(support["scale"], dtype=float)
                vectors = np.asarray(support["training_vectors"], dtype=float)
                threshold = float(support["threshold"])
                if (mean.shape != (len(FEATURES),) or scale.shape != mean.shape
                        or vectors.ndim != 2 or vectors.shape[1] != len(FEATURES)
                        or len(vectors) < 2 or not np.isfinite(mean).all()
                        or not np.isfinite(scale).all() or (scale <= 0).any()
                        or not np.isfinite(vectors).all()
                        or not np.isfinite(threshold) or threshold <= 0):
                    raise ValueError("Invalid profile support reference")
            except Exception as exc:
                raise ModelArtifactError("Crop selection model could not be loaded.") from exc
            self._artifact = artifact
            return artifact

    def metadata(self):
        artifact = self._load()
        return {
            "name": "Crop Selection System",
            "version": artifact["version"],
            "status": "ready",
            "source": artifact["source"],
            "source_md5": artifact["source_md5"],
            "source_sha256": artifact["source_sha256"],
            "license": "CC BY 4.0",
            "output_classes": len(artifact["model"].classes_),
            "crops": [
                {"code": str(crop), "name": crop_display_name(str(crop))}
                for crop in artifact["model"].classes_
            ],
            "features": [
                {"name": PUBLIC_NAMES[name], "minimum": artifact["bounds"][name][0],
                 "maximum": artifact["bounds"][name][1], "reference_range": artifact["quantiles"][name]}
                for name in FEATURES
            ],
            "evaluation": artifact["report"]["metrics"],
            "evaluation_context": {
                "fit_rows": artifact["report"]["fit_rows"],
                "calibration_rows": artifact["report"]["calibration_rows"],
                "test_rows": artifact["report"]["test_rows"],
                "accuracy_wilson_95": artifact["report"]["accuracy_wilson_95"],
                "scope": "Same-source augmented data only; field performance is unmeasured.",
            },
            "model_selection": artifact["report"]["model_selection"],
            "prediction_set": artifact["report"]["prediction_set"],
            "profile_support_check": artifact["report"]["profile_support_check"],
            "limitations": artifact["report"]["limitations"],
        }

    def validate_range(self, payload):
        bounds = self._load()["bounds"]
        errors = {}
        for feature in FEATURES:
            name = PUBLIC_NAMES[feature]
            low, high = bounds[feature]
            if not low <= payload[name] <= high:
                errors[name] = [
                    f"Outside the source data range ({low:.2f}–{high:.2f}). "
                    "A crop cannot be selected reliably for this value."
                ]
        if not errors:
            support = self._load()["profile_support"]
            values = np.asarray([payload[PUBLIC_NAMES[name]] for name in FEATURES], dtype=float)
            scaled = (values - np.asarray(support["mean"])) / np.asarray(support["scale"])
            nearest = np.linalg.norm(np.asarray(support["training_vectors"]) - scaled, axis=1).min()
            if nearest > support["threshold"]:
                errors["non_field_errors"] = [
                    "This combination of values is unlike the profiles used to train the model. "
                    "Check the measurements and units before trying again."
                ]
        return errors

    def predict(self, payload, top_k=3):
        artifact = self._load()
        frame = pd.DataFrame([{feature: float(payload[PUBLIC_NAMES[feature]]) for feature in FEATURES}], columns=FEATURES)
        with self._lock:
            scores = np.asarray(artifact["model"].predict_proba(frame)[0])
        indices = np.argsort(scores)[::-1][:min(top_k, len(scores))]
        candidates = [
            {"rank": rank, "crop": str(artifact["model"].classes_[index]),
             "display_name": crop_display_name(str(artifact["model"].classes_[index])),
             "score": round(float(scores[index]), 6)}
            for rank, index in enumerate(indices, 1)
        ]
        selected_indices = np.flatnonzero(
            1 - scores <= artifact["prediction_set"]["threshold"] + 1e-12
        )
        uncertainty_crops = [
            {"crop": str(artifact["model"].classes_[index]),
             "display_name": crop_display_name(str(artifact["model"].classes_[index]))}
            for index in selected_indices[np.argsort(scores[selected_indices])[::-1]]
        ]
        decision_state = "source_supported" if len(uncertainty_crops) == 1 else "review_needed"
        outside = [
            PUBLIC_NAMES[feature] for feature in FEATURES
            if not artifact["quantiles"][feature][0] <= float(frame.iloc[0][feature]) <= artifact["quantiles"][feature][1]
        ]
        top_crop = candidates[0]["crop"]
        profile_comparison = []
        for feature in FEATURES:
            low, median, high = artifact["crop_profiles"][top_crop][feature]
            value = float(frame.iloc[0][feature])
            profile_comparison.append({
                "feature": PUBLIC_NAMES[feature],
                "entered": value,
                "crop_profile_p10": low,
                "crop_profile_median": median,
                "crop_profile_p90": high,
                "position": "below" if value < low else "above" if value > high else "within",
            })
        return {
            "selected_crop": candidates[0]["crop"],
            "selected_crop_display": candidates[0]["display_name"],
            "candidates": candidates,
            "decision_state": decision_state,
            "prediction_set": {
                "nominal_coverage": 1 - artifact["prediction_set"]["alpha"],
                "crops": uncertainty_crops,
                "scope": "Uncertainty is calibrated only for profiles like the augmented source; it is not a farm success guarantee.",
            },
            "model_version": artifact["version"],
            "outside_reference_range": outside,
            "profile_comparison": profile_comparison,
            "score_note": "Scores rank crop labels in the dataset. They are not calibrated chances of a successful harvest.",
        }

    def healthcheck(self):
        try:
            return {"status": "ready", "model_version": self._load()["version"]}
        except ModelArtifactError as exc:
            return {"status": "unavailable", "detail": str(exc)}


@lru_cache(maxsize=1)
def get_selection_service():
    return SelectionService(settings.SELECTION_MODEL_PATH)
