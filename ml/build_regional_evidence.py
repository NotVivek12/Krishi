"""Build a compact, historical cultivation index from the public CSV snapshot.

This is descriptive evidence, not a suitability model or an input to the
classifier. Run from the repository root: python ml/build_regional_evidence.py
"""

import hashlib
import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SOURCE_FILE = ROOT / "data/raw/india_crop_production_1997_2015.csv"
OUTPUT = ROOT / "data/processed/regional_evidence.json"
EXPECTED_SHA256 = "5b2637058ca4aff2ef7c0e0f2f391bca712300d082693b585f489871fd91d520"
GOVERNMENT_SOURCE = "https://www.data.gov.in/catalog/district-wise-season-wise-crop-production-statistics-0"
MIRROR = "https://github.com/JitendraAmbekar/india-crop-production-analysis"

# Conservative aliases: avoid mapping broad fruit or pulse groups to a crop.
CROP_ALIASES = {
    "rice": "rice", "maize": "maize", "gram": "chickpea",
    "rajmash kholar": "kidneybeans", "arhar/tur": "pigeonpeas",
    "moth": "mothbeans", "moong(green gram)": "mungbean",
    "blackgram": "blackgram", "urad": "blackgram",
    "lentil": "lentil", "masoor": "lentil",
    "pome granet": "pomegranate", "banana": "banana",
    "mango": "mango", "grapes": "grapes", "water melon": "watermelon",
    "apple": "apple", "orange": "orange", "papaya": "papaya",
    "coconut": "coconut", "cotton(lint)": "cotton",
    "jute": "jute", "coffee": "coffee",
}
COLUMNS = ["State_Name", "District_Name", "Crop_Year", "Season", "Crop", "Area", "Production"]


def clean_text(series):
    return series.astype(str).str.strip().str.replace(r"\s+", " ", regex=True)


def main():
    digest = hashlib.sha256(SOURCE_FILE.read_bytes()).hexdigest()
    if digest != EXPECTED_SHA256:
        raise ValueError("Historical crop CSV checksum changed; inspect it before building.")
    raw = pd.read_csv(SOURCE_FILE)
    if list(raw.columns) != COLUMNS or len(raw) != 246091:
        raise ValueError("Unexpected historical crop data schema or row count.")
    data = raw.copy()
    for column in ("State_Name", "District_Name", "Season", "Crop"):
        data[column] = clean_text(data[column])
    data["crop_key"] = data["Crop"].str.casefold().map(CROP_ALIASES)
    data = data[
        data["crop_key"].notna()
        & data["Area"].notna()
        & (data["Area"] > 0)
        & data["Crop_Year"].between(1997, 2015)
    ].copy()
    # Some source rows can repeat a crop under two names in one district/year.
    # Count distinct crop years, and sum reported area only within each year.
    annual = data.groupby(
        ["State_Name", "District_Name", "Season", "crop_key", "Crop_Year"],
        as_index=False,
    )["Area"].sum()

    district_index = {}
    for (state, district, season, crop), group in annual.groupby(
        ["State_Name", "District_Name", "Season", "crop_key"], sort=True
    ):
        key = "|".join((state, district, season))
        district_index.setdefault(key, {})[crop] = {
            "years_observed": int(group["Crop_Year"].nunique()),
            "last_observed_year": int(group["Crop_Year"].max()),
            "median_reported_area_ha": round(float(group["Area"].median()), 1),
        }

    state_index = {}
    for (state, season, crop), group in annual.groupby(
        ["State_Name", "Season", "crop_key"], sort=True
    ):
        key = "|".join((state, season))
        state_index.setdefault(key, {})[crop] = {
            "years_observed": int(group["Crop_Year"].nunique()),
            "last_observed_year": int(group["Crop_Year"].max()),
            "districts_observed": int(group["District_Name"].nunique()),
        }

    states = {
        state: sorted(group["District_Name"].unique().tolist(), key=str.casefold)
        for state, group in data.groupby("State_Name", sort=True)
    }
    artifact = {
        "schema_version": 1,
        "government_source": GOVERNMENT_SOURCE,
        "mirror": MIRROR,
        "source_sha256": digest,
        "source_rows": len(raw),
        "mapped_rows": len(data),
        "year_min": int(raw["Crop_Year"].min()),
        "year_max": int(raw["Crop_Year"].max()),
        "seasons": sorted(data["Season"].unique().tolist()),
        "states": states,
        "district_index": district_index,
        "state_index": state_index,
        "crop_aliases": CROP_ALIASES,
        "limitations": [
            "Historical cultivation is not evidence of suitability or future yield for an individual field.",
            "This public mirror ends in 2015 and may be incomplete or differ from current official records.",
            "Only exact mapped crop names are counted; an absent record does not mean a crop cannot grow there.",
        ],
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(artifact, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
    print(json.dumps({
        "source_rows": len(raw), "mapped_rows": len(data),
        "states": len(states), "district_groups": len(district_index),
        "state_groups": len(state_index), "output_bytes": OUTPUT.stat().st_size,
    }, indent=2))


if __name__ == "__main__":
    main()
