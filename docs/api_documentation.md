# Krishi Crop Selection API

Base URL for local development: `http://127.0.0.1:8000`

All request and response bodies use JSON. Authenticated endpoints require:

```text
Authorization: Bearer <access-token>
```

Every response includes an `X-Request-ID` header for tracing.

## Endpoints

| Method | Path | Authentication | Purpose |
| --- | --- | --- | --- |
| GET | `/health/` | Public | Check database and model readiness |
| GET | `/api/health/` | Public | Namespaced health-check alias |
| GET | `/api/model/metadata/` | Public | Legacy synthetic model metadata |
| GET | `/api/selection/metadata/` | Public | Get primary model fields, source and evaluation |
| GET | `/api/regions/` | Public | List historical state/season coverage; `?state=...` adds districts |
| POST | `/api/select/` | Public or optional JWT | Select ranked crop labels; save when authenticated |
| POST | `/api/predict/` | Public or optional JWT | Legacy synthetic experiment endpoint |
| GET | `/api/predictions/` | JWT | List the current user's predictions |
| GET | `/api/predictions/{id}/` | JWT | Get one owned prediction |
| POST | `/api/predictions/{id}/feedback/` | JWT | Create or update prediction feedback |
| GET/POST/DELETE | `/api/predictions/{id}/outcome/` | JWT | Read, submit/update or delete an owned consented field outcome |
| POST | `/api/auth/register/` | Public | Register and receive JWT tokens |
| POST | `/api/auth/token/` | Public | Log in and receive JWT tokens |
| POST | `/api/auth/token/refresh/` | Public | Rotate an access token |
| GET/PATCH | `/api/auth/me/` | JWT | Read or update the current profile |
| POST | `/api/auth/logout/` | JWT | Blacklist a refresh token |

## Primary crop selection

`POST /api/select/`

```json
{
  "nitrogen": 90,
  "phosphorus": 42,
  "potassium": 43,
  "temperature": 20.9,
  "humidity": 82,
  "soil_ph": 6.5,
  "rainfall": 202.9,
  "state": "Andhra Pradesh",
  "district": "ANANTAPUR",
  "season": "Kharif",
  "top_k": 3
}
```

All seven measurements are required. `top_k` is optional and accepts 1–5.
The location fields are optional; when used, state and season are required
together and district is optional. They attach historic cultivation evidence
without changing classifier scores or ranks.
The metadata endpoint provides observed source-data bounds, 1st–99th percentile reference
ranges, source URL and checksum, holdout metrics and limitations. Units for N,
P and K are unspecified in the source dataset. Rainfall is in mm, temperature
is in °C and humidity is in percent. The rainfall accumulation period is not
defined by the publisher.

The response contains `selection_id`, `selected_crop`, ranked `candidates`
with `score`, `outside_reference_range`, `profile_comparison`, `score_note`,
`model_version`, `created_at`, `decision_state` (`source_supported` or
`review_needed`) and `prediction_set`
with crop labels passing the 95% source-data uncertainty check. An empty set
asks for review even when a top-ranked label is shown. This check has only
same-source marginal coverage under exchangeability; it is not a farm-level
confidence or success probability. The metadata endpoint reports five-fold
model comparison, the 70/15/15 data split and untouched-test metrics.
With location context the response also contains `regional_evidence`,
including the source years, basis (district or state), and observed crop years
for each ranked crop. These are historical records through 2015, not
suitability or yield estimates. Scores are uncalibrated ranking values, not crop-success
probabilities. Inputs outside the observed source-data bounds, in a combination
unlike the training profiles, invalid, missing, non-finite or unknown inputs
return HTTP 400. The combined-profile threshold is learned from training rows
only and reported in metadata; it is a dataset support check, not an agronomic
suitability test.
`profile_comparison` uses the 10th, median and 90th percentiles for the top
crop's *training* rows. It is descriptive and does not identify causal factors.
Unavailable model artifacts return HTTP 503. Anonymous profiles are processed
without being saved; `selection_id` and `created_at` are null. Authenticated
selections are saved and available through the existing history endpoints.

## Consented field outcomes

Only a JWT-authenticated owner of a saved `/api/select/` record can submit an
outcome. Anonymous selections have no saved ID. `POST` creates or replaces the
one outcome for that selection; `GET` reads it and `DELETE` withdraws and
deletes it. Example:

```json
{
  "planted_crop": "rice",
  "field_code": "plot-01",
  "soil_measurement_source": "lab_report",
  "nutrient_unit": "kg_ha",
  "rainfall_period_days": 120,
  "status": "harvested",
  "sowing_date": "2024-06-15",
  "harvest_date": "2024-11-20",
  "area_hectares": "1.2500",
  "harvest_kg": "4200.00",
  "harvest_weight_method": "weighed",
  "consent_for_research": true
}
```

Status may be `planted`, `harvested` or `failed`. A harvested report requires a
positive weight and valid harvest date. A planted report cannot yet include a
harvest. Sowing must be on or after the saved selection date so retrospective
reports cannot be mistaken for prospective evaluation. The API derives
`yield_kg_per_hectare` for harvested records. Consent
must be explicit; these records are self-reported and excluded from automatic
model training until units, methods, outcomes and sampling bias are reviewed.
`field_code` should be a pseudonymous identifier reused for the same field;
do not put a name or address in it. Soil source accepts `lab_report`, `sensor`,
`estimate` or `unknown`; nutrient units accept `kg_ha`, `mg_kg`,
`source_scale` or `unknown`. The source model's nutrient units remain undefined,
so recording a known laboratory unit does not make those values directly
comparable. `rainfall_period_days` may be omitted if unknown. Harvest weight
method accepts `weighed`, `estimated` or `unknown`, but harvested reports must
say whether the weight was weighed or estimated.

## Legacy synthetic experiment

`POST /api/predict/`

```json
{
  "soil": "Alluvial soil",
  "season": "kharif",
  "sown": "Jun",
  "water_source": "irrigated",
  "soil_ph": 7.6,
  "crop_duration": 116.9,
  "temperature": 26.9,
  "water_required": 2462.3,
  "relative_humidity": 73.8,
  "nitrogen": 82.4,
  "phosphorus": 40.7,
  "potassium": 42.2,
  "top_k": 3
}
```

The metadata endpoint is the canonical source for allowed category values and
numeric ranges. Category matching is case-insensitive and normalizes repeated
whitespace. The original training names (`SOIL`, `TEMP`, `N`, and so on) are
also accepted for compatibility.

Successful response:

```json
{
  "prediction_id": "5be4a7e0-b6ca-45bc-96f9-693185be634c",
  "predicted_crop": "Rice",
  "confidence": 0.93,
  "recommendations": [
    {"rank": 1, "crop": "Rice", "confidence": 0.93},
    {"rank": 2, "crop": "Maize", "confidence": 0.04},
    {"rank": 3, "crop": "Cotton", "confidence": 0.01}
  ],
  "model_version": "rf-12-character-hash",
  "created_at": "2026-07-21T00:00:00Z"
}
```

Invalid categories, out-of-range numbers, missing fields, conflicting aliases,
and unknown fields return HTTP 400 with field-level errors. A missing or corrupt
model returns HTTP 503.

## Authentication

Register with a unique username and email:

```json
{
  "username": "farmer",
  "email": "farmer@example.com",
  "password": "a-strong-password",
  "first_name": "Asha",
  "last_name": "Patel"
}
```

Registration and login return `access` and `refresh` tokens. Access tokens
expire after 30 minutes by default. Refresh tokens expire after seven days and
rotate when used. Prediction history and feedback are isolated by user; another
user receives HTTP 404 for an unowned prediction.

## Pagination and throttling

Prediction history is paginated with 20 records per page. Default throttles are
30 requests per minute for anonymous clients and 120 per minute for
authenticated users. Both values are configurable through environment
variables.
