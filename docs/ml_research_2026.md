# Crop Selection System: evidence and ML research

Research date: 24 September 2026. The target task is **pre-sowing crop
selection for a specific field**. A crop label in a curated dataset, a crop
previously grown nearby, modeled agro-ecological suitability, and a measured
harvest outcome are four different targets. They must not be merged as if they
were interchangeable ground truth.

## Source screening

| Source | What it can establish | Decision |
| --- | --- | --- |
| [Figshare 2,200-profile dataset](https://figshare.com/articles/dataset/Crop_Recommendation_dataset/26308696) | A reproducible seven-input, 22-label pattern task; publisher says it was augmented | Train the profile classifier, but label all scores as same-source research results. |
| [India district crop statistics](https://www.data.gov.in/catalog/district-wise-season-wise-crop-production-statistics-0) | Reported cultivated area and production by district, season and year; local mirror ends in 2015 | Show historical cultivation separately. Neither presence nor yield identifies the best crop for a field. |
| [Nashik measured-soil workbook](https://www.kaggle.com/datasets/daminijadhav2003/crop-predication-dataset-based-on-nashik-region) | Publisher-reported measured soil for 1,239 rows | Archive and audit. It lacks three required climate fields, has four impossible pH entries, and has no matching N/P/K units or verified harvest outcomes. Do not pool with Figshare. |
| [State crop/soil/weather collection](https://www.kaggle.com/datasets/anshumish/crop-yield-data-with-soil-and-weather-dataset) | State-level historical aggregates through 2020, according to its publisher | Do not train the field classifier. Soil is one constant row per state, and the published collection does not establish a field-level join. In a local comparison, only about 91% of matched 1997–2015 area rows and 90% of production rows agree within 0.1% with our older district aggregation; some crops have unit-scale mismatches. |
| [FAO GAEZ v5](https://www.fao.org/gaez/en) | Modeled crop suitability and attainable yields at high spatial resolution under explicit climate, water and management assumptions | Strong future independent evidence layer, subject to crop mapping, geolocation, license, management-scenario choice and local validation. It is not a measured farm harvest label. |
| [ICRISAT VDSA](https://vdsa.icrisat.org/vdsa-database.aspx) | Plot/cultivation schedules, rainfall, crop area and production | Promising prospective external validation source; access requires registration and the measurement schema must be reviewed first. |

The current direct [DES APY query](https://data.desagri.gov.in/website/apy-query-report-web)
could not be downloaded in this environment. Do not imply that a 2015 snapshot
is current. See [data provenance](../data/SOURCES.md) for checksums and raw
artifact details.

## Hypotheses tested in code

1. **Model comparison before final evaluation.** Five fixed classifiers are
   compared with five-fold stratified cross-validation on 70% of the augmented
   source. Fifteen percent is reserved for uncertainty calibration and the
   final 15% is untouched until all choices are made. The selected histogram
   gradient boosting model had five-fold macro F1 of 0.9928 and test macro F1
   of 0.9909. Random forest had nearly identical cross-validation macro F1;
   the tiny difference does not establish meaningful superiority. See
   [scikit-learn's discussion of selection bias](https://scikit-learn.org/1.5/auto_examples/model_selection/plot_nested_cross_validation_iris.html).
2. **Defer uncertain source profiles.** A separate calibration split sets a
   95% nominal split-conformal label-set threshold. On 330 untouched
   same-source rows, 323 had one passing crop, seven had no passing crop, and
   all three point-classifier errors were among the seven deferred rows.
   Observed set coverage was 97.88%. This is a small same-source result, not
   a field guarantee. The finite-sample marginal coverage premise requires
   exchangeability with calibration data; see
   [Angelopoulos and Bates](https://arxiv.org/abs/2107.07511).
3. **Reject unsupported combinations.** Even when each field is within its
   individual range, the API rejects profiles farther from every fitting row
   than a threshold learned from fitting data only. It detects unusual
   dataset combinations, not agronomic impossibility.
4. **Build a real outcome loop.** Authenticated users may submit an explicit,
   consented, self-reported planted/harvested/failed outcome for an owned
   selection and later delete it. Sowing must follow the recorded selection
   time, preserving a prospective evaluation timeline. These records are **not** automatically
   added to training. A field-evaluation dataset needs verified measurement
   methods, plot and season identifiers, quality checks, and independent
   expert review before modeling.

The source benchmark lives in `reports/selection_evaluation.json` and can be
recreated with `python ml/train_selection.py`. The measured-soil audit is in
`reports/nashik_dataset_audit.json`; the state-collection audit is in
`reports/state_collection_audit.json`. The served model version is a stable
fingerprint of the source, training code, dependency version, prediction
behavior and support thresholds. Repeated training with identical inputs
produced the same version in the verification run.

## Criteria for a credible field model

The next data collection must record pre-sowing features with units and
methods, location at an appropriate privacy-preserving resolution, season,
water source, selected and planted crop, management, harvested area and weight,
and whether measurements are self-reported or independently checked. Soil
values need a documented conversion or separate models by measurement method.
The observed crop is not necessarily the optimal crop: unplanted alternatives
have no observed harvest outcome. We should evaluate a decision policy only
when comparison data or expert-designed trials support it.

Evaluation should hold out **farms, districts and seasons**, compare with
local agronomists and crop-planning baselines, measure yield/profit/water
tradeoffs and failure rates, and report calibration and abstention under data
shift. Results must be reviewed by agronomists and tested with farmers in
their language and connectivity conditions. Until then, “best in the world”
and farm-level accuracy are unverified claims.
