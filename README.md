# Krishi — Crop Selection System

Krishi is a crop selection workspace. Its primary seven-input model ranks crop
labels from a [public Figshare dataset](https://figshare.com/articles/dataset/Crop_Recommendation_dataset/26308696).
The interface shows ranked matches, flags unusual inputs, defers source-data
uncertainty cases, and explains the
evidence limits. The repository also contains earlier synthetic-data and
federated-learning experiments, separate from the primary selection flow.
Inputs outside the public training data's observed range, or in combinations
unlike its training profiles, are rejected. This check only detects unusual
dataset patterns; it does not validate agronomic suitability. An
optional state, district and season adds **historical cultivation context**
from 246,091 records dated 1997–2015; it does not change model ranking.

## Run locally

From the repository root, create a Python 3.11 virtual environment and run:

```powershell
pip install -r backend/requirements.txt
python backend/manage.py migrate
python backend/manage.py runserver
```

Open `http://127.0.0.1:8000/`. The primary API endpoints are
`POST /api/select/` and `GET /api/selection/metadata/`. Verify service health:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health/
```

## Data and model

The source CSV is stored in `data/raw/figshare_crop_recommendation_26308696.csv`
with MD5 `5e743dd4cf49f84d23a904cd51c9b5b8`. The publisher, Saroj Mali,
licenses it under CC BY 4.0 and describes it as augmented from Indian rainfall,
climate and fertilizer data. Individual field observations and outcomes are
not independently verified. The source does not define N, P or K measurement
units. Laboratory kg/ha values should not be substituted without validating
the scale.

Retrain and generate the evaluation report with `python ml/train_selection.py`.
The script verifies the source checksum and schema and writes
`ml/models/selection_model.joblib` and `reports/selection_evaluation.json`.
Five classifiers are compared by five-fold cross-validation on the fitting
split. A separate split calibrates a 95% source-data uncertainty check, and an
untouched test split reports the final metrics. This is an internal augmented
data benchmark; it does not establish performance on new farms, regions or
seasons. Model scores remain ranking values, not chances of harvest success.
The report also measures the combined-profile support check and how often the
uncertainty check defers an ambiguous or unsupported source profile.

An additional [Nashik field-soil dataset](https://www.kaggle.com/datasets/daminijadhav2003/crop-predication-dataset-based-on-nashik-region)
was acquired and audited with `python ml/audit_nashik_source.py`. It is kept
separate because it lacks three required climate features and compatible
nutrient units; see [source decisions](data/SOURCES.md).
We also acquired and audited a newer state-level crop, soil and weather
collection with `python ml/audit_state_collection.py`; it was excluded because
field-level joins and some production units cannot be verified.

`GET /api/regions/` supplies supported states and seasons; passing
`?state=Assam` returns districts. The regional index can be rebuilt with
`python ml/build_regional_evidence.py`. See [data/SOURCES.md](data/SOURCES.md)
and [market research](docs/market_research_2026.md) for provenance and
product decisions. [ML research](docs/ml_research_2026.md) records the
hypotheses, source screening and field-validation requirements. Authenticated
callers can submit a consented, self-reported field outcome for an owned
selection through the API. Those reports are not automatically used to train.

## Verify

Run the test suite from the repository root:

```powershell
pytest
python backend/manage.py check
```

For container deployment, copy `.env.example` to `.env`, replace the secret,
and run:

```powershell
docker compose up --build
```

See `docs/api_documentation.md` for endpoint contracts and
`docs/deployment_guide.md` for production configuration.
