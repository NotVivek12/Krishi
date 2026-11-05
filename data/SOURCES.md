# Dataset provenance

## Primary crop selection data

- **Title:** Crop Recommendation dataset (source title; Krishi uses it for crop selection)
- **Creator:** Saroj Mali
- **Publisher:** Figshare, version 2, 16 July 2024
- **URL:** https://figshare.com/articles/dataset/Crop_Recommendation_dataset/26308696
- **License:** CC BY 4.0
- **Downloaded:** 23 September 2026
- **Original file:** `Crop_recommendation.csv`
- **Local file:** `raw/figshare_crop_recommendation_26308696.csv`
- **MD5 supplied by Figshare:** `5e743dd4cf49f84d23a904cd51c9b5b8`
- **Rows / labels:** 2,200 / 22
- **Changes to raw file:** None

The publisher describes the data as augmented from Indian rainfall, climate
and fertilizer sources. It does not provide per-row farm identifiers, years,
locations, measurement protocols, N/P/K units, or the rainfall accumulation
period. We cannot verify that rows are direct field observations or that crop
labels represent successful harvests. The model is therefore a research
pattern matcher and needs local field validation before planting decisions.

## Historical district crop context

- **Government catalog:** https://www.data.gov.in/catalog/district-wise-season-wise-crop-production-statistics-0
- **Data provider:** Directorate of Economics and Statistics, Department of
  Agriculture and Farmers Welfare, Government of India
- **License:** Government Open Data License - India, https://data.gov.in/godl
- **Public mirror used for acquisition:** https://github.com/JitendraAmbekar/india-crop-production-analysis
- **Local raw file:** `raw/india_crop_production_1997_2015.csv`
- **Snapshot:** 246,091 records, 1997–2015, 33 states and union territories
- **SHA-256:** `5b2637058ca4aff2ef7c0e0f2f391bca712300d082693b585f489871fd91d520`
- **Derived file:** `processed/regional_evidence.json`
- **Processing:** `ml/build_regional_evidence.py` trims whitespace, maps
  conservative crop aliases to the 22 classifier labels, removes rows without
  positive area, then aggregates unique crop years and reported area by
  district, state and season. 82,085 rows match mapped crop labels.

The mirror attributes its CSV to the government catalog. Direct byte-for-byte
identity with the current government export has not been verified. Production
units vary by crop and are not used in this feature. The derived index is
**historical cultivation context only**; it does not train the profile
classifier, estimate yield, or change crop ranking. An absent record may mean
missing data, a naming difference, or that a crop was not cultivated in the
snapshot. The data ends in 2015.

Attribution: Directorate of Economics and Statistics, Department of
Agriculture and Farmers Welfare, Government of India, *District-wise,
season-wise crop production statistics*, Open Government Data Platform India,
https://www.data.gov.in/catalog/district-wise-season-wise-crop-production-statistics-0.
Published under the [Government Open Data License - India](https://data.gov.in/godl).
The government has not endorsed Krishi or the public mirror used here.

## Measured-soil candidate screened separately

- **Publisher page:** https://www.kaggle.com/datasets/daminijadhav2003/crop-predication-dataset-based-on-nashik-region
- **License listed there:** CC0: Public Domain
- **Local archive:** `raw/nashik_field_soil_samples.zip`
- **SHA-256:** `f8a4dd6f3f85edaf9a1038bf0ff75617e5917a2c8630a478290c8142d1258d37`
- **Audit:** `python ml/audit_nashik_source.py`, output in `reports/nashik_dataset_audit.json`

The publisher describes these as measured soil samples from Nashik. The
workbook has 1,239 rows and 15 crop labels; five labels overlap the primary
model. It has pH, EC, CaCO3, OC, N, P and K, but no temperature, humidity or
rainfall. Four pH entries exceed the physically valid 0–14 range. N/P/K units
and measurement protocols cannot be aligned with the primary source from the
published metadata. Its crop labels also are not verified harvest outcomes.
For these reasons the archive is retained for research screening and **not
merged into training or served as field validation**.

## Newer state-level collection screened separately

- **Publisher page:** https://www.kaggle.com/datasets/anshumish/crop-yield-data-with-soil-and-weather-dataset
- **License listed there:** CC0: Public Domain
- **Local archive:** `raw/state_crop_yield_soil_weather_candidate.zip`
- **SHA-256:** `c2ee9d6dfdd24215cbd61f0dbd1ed5110d101f4abcaa3110f02071c96bed94be`
- **Audit:** `python ml/audit_state_collection.py`, output in `reports/state_collection_audit.json`

The archive has 19,689 state/crop/year rows to 2020, 30 state-level soil rows
and 720 state/year weather rows. Those values cannot be treated as measured
field/season conditions. Of 12,827 exact pre-2016 crop/state/season/year keys
matched to our district-source aggregation, 91.37% of area values and 90.34%
of production values agree within 0.1% or one unit. Eighty-three matched
production ratios differ by at least 100-fold. Until provenance and units are
reconciled, its 2016–2020 rows are **not** added to the regional evidence or
used for training.

Other CSV files in `raw/` predate this work and are not used by the primary
selection flow. Their provenance should be reviewed before future use.
