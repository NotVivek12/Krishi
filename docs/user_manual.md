# Krishi user manual

## Start

Run the commands in [README.md](../README.md), then open
`http://127.0.0.1:8000/`. The home page and selection form work without an
account.

## Make a selection

1. Enter nitrogen, phosphorus and potassium on the scale used by the public
   training dataset. Its publisher does **not** specify laboratory units, so
   values from a Soil Health Card should not be copied across without checking
   scale and method. Use **Load example** only to try the interface.
2. Enter soil pH, temperature in °C, humidity in %, and rainfall in mm. The
   source does not define the rainfall accumulation period. The app rejects
   values beyond any observed training value and flags values outside the
   dataset's middle 98%. It also asks you to review combinations that are
   unlike the profiles used to train the model, even when each value alone is
   within its allowed range.
3. Optionally choose a state and season; choose a district for a more local
   historical record. Location is used only for the separate cultivation
   panel. It does not change the model ranking.
4. Select **Explore crop matches**. Open **Compare inputs with this crop's
   dataset profiles** to see the top crop's training ranges. **Copy a
   plain-language summary** to save or share the result yourself.

The result includes a source-data uncertainty check. If it says **review
needed**, the ranking is exploratory: no crop passed the calibrated check for
this input. Recheck the input values and units. Even when one crop passes, the
check only describes profiles resembling the augmented training source and
does not certify suitability for your field.

The ranked values are classifier scores for crop labels, not estimated
harvest-success probabilities. The model can assign a score very close to 1
for a familiar source-data pattern; that is not a 100% chance of success on a
farm. The display shows four decimal places and bounds extreme scores so
rounding does not turn a near-1 score into 1.00. A historical record shows
that a crop was reported in the selected area and season in 1997–2015. The
absence of a record does not rule a crop out. Neither source estimates farm
yield or profit.

## Before planting

Check a local agronomist's advice, soil measurement methods, irrigation and
water access, seed availability and timing. The workspace links to the
[Soil Health Card](https://soilhealth.dac.gov.in/),
[IMD Agromet advisories](https://imdagrimet.gov.in/), and
[e-NAM market information](https://www.enam.gov.in/web/dashboard/Agm_Enam_ctrl).
Current market prices are not harvest-time price forecasts.

## Data handling

Anonymous field profiles are not saved by the API. Authenticated API callers
can view their own saved selection history, leave feedback, and submit a
consented self-reported planting or harvest outcome for a saved selection.
They can delete that outcome to withdraw it. No outcomes are used in automatic
model training. The public
workspace does not send soil values to an external weather or market service.
The source citations and limitations are in [data/SOURCES.md](../data/SOURCES.md).
