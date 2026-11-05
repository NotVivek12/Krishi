"""Read-only historical cultivation evidence, kept separate from ML scoring."""

import json
import threading
from functools import lru_cache
from pathlib import Path

from django.conf import settings


class RegionalDataError(RuntimeError):
    pass


def key(value):
    return " ".join(str(value).split()).casefold()


class RegionalService:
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
            try:
                artifact = json.loads(self.artifact_path.read_text(encoding="utf-8"))
                if (artifact["schema_version"] != 1 or not artifact["states"]
                        or not isinstance(artifact["district_index"], dict)
                        or not isinstance(artifact["state_index"], dict)
                        or artifact["year_min"] > artifact["year_max"]):
                    raise ValueError("Invalid regional evidence artifact")
                self._state_names = {key(name): name for name in artifact["states"]}
                self._season_names = {key(name): name for name in artifact["seasons"]}
                self._district_names = {
                    state: {key(name): name for name in districts}
                    for state, districts in artifact["states"].items()
                }
            except (OSError, ValueError, KeyError, TypeError) as exc:
                raise RegionalDataError("Historical cultivation data is unavailable.") from exc
            self._artifact = artifact
            return artifact

    def metadata(self, state=None):
        artifact = self._load()
        response = {
            "states": sorted(artifact["states"], key=str.casefold),
            "seasons": artifact["seasons"],
            "year_min": artifact["year_min"],
            "year_max": artifact["year_max"],
            "source_rows": artifact["source_rows"],
            "mapped_rows": artifact["mapped_rows"],
            "government_source": artifact["government_source"],
            "mirror": artifact["mirror"],
            "source_sha256": artifact["source_sha256"],
            "limitations": artifact["limitations"],
        }
        if state:
            canonical = self._state_names.get(key(state))
            if canonical is None:
                raise ValueError("Unknown state.")
            response["state"] = canonical
            response["districts"] = artifact["states"][canonical]
        return response

    def normalize_context(self, state=None, season=None, district=None):
        if not any((state, season, district)):
            return {}, {}
        self._load()
        errors = {}
        if not state:
            errors["state"] = ["Choose a state for historical context."]
        if not season:
            errors["season"] = ["Choose a season for historical context."]
        if errors:
            return {}, errors
        canonical_state = self._state_names.get(key(state))
        canonical_season = self._season_names.get(key(season))
        if canonical_state is None:
            errors["state"] = ["Choose a listed state."]
        if canonical_season is None:
            errors["season"] = ["Choose a listed season."]
        if errors:
            return {}, errors
        canonical_district = None
        if district:
            canonical_district = self._district_names[canonical_state].get(key(district))
            if canonical_district is None:
                errors["district"] = ["Choose a district in the selected state."]
        return {"state": canonical_state, "season": canonical_season,
                **({"district": canonical_district} if canonical_district else {})}, errors

    def evidence(self, context, candidates):
        if not context:
            return None
        artifact = self._load()
        state = context["state"]
        season = context["season"]
        district = context.get("district")
        if district:
            records = artifact["district_index"].get("|".join((state, district, season)), {})
            basis = "district"
        else:
            records = artifact["state_index"].get("|".join((state, season)), {})
            basis = "state"
        return {
            "state": state,
            "district": district,
            "season": season,
            "basis": basis,
            "year_min": artifact["year_min"],
            "year_max": artifact["year_max"],
            "source": artifact["government_source"],
            "mirror": artifact["mirror"],
            "crops": [
                {"crop": candidate["crop"], "display_name": candidate["display_name"],
                 "observed": candidate["crop"] in records,
                 **(records.get(candidate["crop"]) or {})}
                for candidate in candidates
            ],
            "note": (
                "Historical cultivation is context only. A missing record does not mean "
                "a crop is unsuitable, and an observed crop does not predict farm yield."
            ),
        }

    def healthcheck(self):
        try:
            artifact = self._load()
            return {"status": "ready", "year_max": artifact["year_max"]}
        except RegionalDataError as exc:
            return {"status": "unavailable", "detail": str(exc)}


@lru_cache(maxsize=1)
def get_regional_service():
    return RegionalService(settings.REGIONAL_EVIDENCE_PATH)
