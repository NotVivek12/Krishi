# Crop Selection System: market and data research

Research date: 23 September 2026. Intended first market: Indian growers and
extension workers planning a crop before sowing. This is a product hypothesis,
not a claim of user validation.

## What exists

| Service | Verified public offering | Implication for Krishi |
| --- | --- | --- |
| [DeHaat](https://dehaat.in/) | Soil testing, inputs, advisory, finance and market linkages through an extensive service network | A seven-field classifier alone is not a complete farm decision workflow. |
| [Plantix](https://plantix.net/en/download/) | Photo-based disease detection, cultivation information, expert community and fertilizer calculator | Crop health support is mature; Krishi should focus on **pre-sowing selection** and evidence, its distinct job. |
| [Soil Health Card Portal](https://www.nic.gov.in/project/soil-health-card-portal/) | Laboratory soil status, local units and multilingual cards | A trustworthy measurement source exists, but the current public crop-classification dataset does not specify matching N/P/K units. Do not auto-import or equate those values. |
| [IMD Agromet](https://imdagrimet.gov.in/) | District and crop-specific advisories and weather information | Offer a route to current local advisory; do not silently substitute a short forecast for an undefined rainfall period in the model. |
| [DES APY](https://data.desagri.gov.in/website/apy-query-report-web) | Area, production and yield by geography, crop, season and year | Show historical cultivation as separate evidence. It is not a suitability label or a forecast. |
| [e-NAM / AGMARKNET](https://www.enam.gov.in/web/dashboard/Agm_Enam_ctrl) | Market price dashboard | Link to current market information before a farmer commits to a crop. Avoid fabricated profit estimates. |

## User needs supported by research

Indian farmer studies describe language, connectivity, literacy and trust as
adoption barriers. A [2026 farmer survey](https://www.extensionjournal.com/archives/2026.v9.i1.G.2955)
reported limited connectivity and digital literacy among respondents, while
the [government Soil Health Card service](https://www.nic.gov.in/project/soil-health-card-portal/)
uses local units and many languages. These findings motivate a compact mobile
workflow, plain language, explicit data provenance and shareable results.
They do **not** establish that this exact interface works for farmers; field
usability testing is still required.

## Product decision

The system should answer a narrow question: **which crop labels resemble the
entered soil and climate profile, and what independent local evidence should
be checked before choosing one?** The classifier's score is a pattern score
from an augmented public dataset. Historical cultivation, current weather,
market conditions and a soil test belong in separate evidence blocks.

This avoids three misleading shortcuts:

1. Treating a high same-dataset accuracy as measured field success.
2. Treating a crop grown in a district as proof it is suitable for a specific farm.
3. Treating current mandi prices as a forecast of harvest-time profit.

## Implementation priorities

1. Add optional state, district and season context using a traceable historical
   area/production snapshot. Preserve classifier ordering.
2. Make data range and unit limitations visible in the form and result.
3. Show how inputs compare with each crop's training profiles, as descriptive
   evidence rather than a causal explanation.
4. Add direct links to official soil, weather, agricultural statistics and
   market services at the point of decision.
5. Provide a clear path for collecting consented, measured farm outcomes.

## Data acquisition decision

The [government crop production catalog](https://www.data.gov.in/catalog/district-wise-season-wise-crop-production-statistics-0)
describes district, season, crop, year, area and production records. A
[public GitHub mirror](https://github.com/JitendraAmbekar/india-crop-production-analysis)
contains 246,091 rows for 1997–2015 and identifies the government catalog as
its source. The mirror is used as a **historical context snapshot** because the
government portal's direct export was not available through this workflow.
It must be labeled with both sources and the mirror limitation. Records after
2015 cannot be inferred from this file.

The existing [Figshare dataset](https://figshare.com/articles/dataset/Crop_Recommendation_dataset/26308696)
contains 2,200 augmented profiles with 22 crop labels. It trains the profile
classifier, but has no location, season, outcome or verified nutrient units.
Joining the two files row by row would invent observations; they remain
separate evidence sources.

A separate [Nashik soil workbook](https://www.kaggle.com/datasets/daminijadhav2003/crop-predication-dataset-based-on-nashik-region)
is described by its publisher as field-sampled soil data. We acquired and
audited it: 1,239 rows, 15 crop labels, five overlapping the primary model,
three missing climate fields, and four pH values above 14. Without compatible
nutrient units or actual harvest outcomes, it cannot safely be added to the
seven-input training set. See `reports/nashik_dataset_audit.json`.
