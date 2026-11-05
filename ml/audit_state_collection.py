"""Audit a newer state-level data candidate against the historical district file.

Run from the repository root: python ml/audit_state_collection.py
This candidate is not part of the deployed crop selection model.
"""

import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "data/raw/state_crop_yield_soil_weather_candidate.zip"
DISTRICTS = ROOT / "data/raw/india_crop_production_1997_2015.csv"
REPORT = ROOT / "reports/state_collection_audit.json"
EXPECTED_ARCHIVE_SHA256 = "c2ee9d6dfdd24215cbd61f0dbd1ed5110d101f4abcaa3110f02071c96bed94be"
EXPECTED_DISTRICT_SHA256 = "5b2637058ca4aff2ef7c0e0f2f391bca712300d082693b585f489871fd91d520"


def normalize(frame, columns):
    for column in columns:
        frame[column] = frame[column].astype(str).str.strip().str.casefold()
    return frame


def main():
    if hashlib.sha256(ARCHIVE.read_bytes()).hexdigest() != EXPECTED_ARCHIVE_SHA256:
        raise ValueError("State candidate archive checksum changed")
    if hashlib.sha256(DISTRICTS.read_bytes()).hexdigest() != EXPECTED_DISTRICT_SHA256:
        raise ValueError("District source checksum changed")
    with ZipFile(ARCHIVE) as bundle:
        if set(bundle.namelist()) != {
            "crop_yield.csv", "state_soil_data.csv", "state_weather_data_1997_2020.csv"
        }:
            raise ValueError("Unexpected state candidate archive contents")
        crops = pd.read_csv(bundle.open("crop_yield.csv"))
        soil = pd.read_csv(bundle.open("state_soil_data.csv"))
        weather = pd.read_csv(bundle.open("state_weather_data_1997_2020.csv"))
    if list(crops) != ["crop", "year", "season", "state", "area", "production", "fertilizer", "pesticide", "yield"]:
        raise ValueError("Unexpected candidate crop schema")
    if list(soil) != ["state", "N", "P", "K", "pH"]:
        raise ValueError("Unexpected candidate soil schema")
    if list(weather) != ["state", "year", "avg_temp_c", "total_rainfall_mm", "avg_humidity_percent"]:
        raise ValueError("Unexpected candidate weather schema")
    district = pd.read_csv(DISTRICTS)
    normalize(crops, ["crop", "season", "state"])
    normalize(district, ["Crop", "Season", "State_Name"])
    grouped = district.groupby(
        ["State_Name", "Crop_Year", "Season", "Crop"], as_index=False
    )[["Area", "Production"]].sum(min_count=1)
    matched = crops.merge(
        grouped, left_on=["state", "year", "season", "crop"],
        right_on=["State_Name", "Crop_Year", "Season", "Crop"], how="inner",
    )
    comparable = matched[matched["year"] <= 2015]
    area_agreement = np.isclose(comparable["area"], comparable["Area"], rtol=0.001, atol=1)
    production_agreement = np.isclose(
        comparable["production"], comparable["Production"], rtol=0.001, atol=1
    )
    positive = comparable[(comparable["production"] > 0) & (comparable["Production"] > 0)]
    ratio = positive["production"] / positive["Production"]
    report = {
        "title": "State-level crop, soil and weather collection admission audit",
        "source": "https://www.kaggle.com/datasets/anshumish/crop-yield-data-with-soil-and-weather-dataset",
        "source_sha256": EXPECTED_ARCHIVE_SHA256,
        "license_listed": "CC0: Public Domain",
        "crop_rows": len(crops),
        "soil_state_rows": len(soil),
        "weather_state_year_rows": len(weather),
        "crop_year_min": int(crops["year"].min()),
        "crop_year_max": int(crops["year"].max()),
        "crop_rows_after_2015": int((crops["year"] > 2015).sum()),
        "pre_2016_crop_rows": int((crops["year"] <= 2015).sum()),
        "pre_2016_exact_key_matches_to_district_source": len(comparable),
        "area_agreement_within_0_1_percent_or_1_unit": round(float(area_agreement.mean()), 4),
        "production_agreement_within_0_1_percent_or_1_unit": round(float(production_agreement.mean()), 4),
        "matched_rows_with_100x_or_more_production_ratio": int((ratio >= 100).sum()),
        "decision": "Research archive only. State-constant soil and annual weather cannot be represented as measured values for each field or crop season; source units and some historical production values need reconciliation. No training or inference use.",
    }
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
