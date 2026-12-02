# Business question and analysis

Managers need an estimate of total revenue over the coming 30 calendar days,
both for individual countries and for the business overall. Different managers
can request forecasts on different days of a month. MAE expresses the typical
absolute revenue error; RMSE gives extra weight to large misses; WAPE expresses
total absolute error relative to total absolute realized revenue.

## Hypotheses and ideal data

The experiments test whether recent revenue predicts the next 30-day total,
whether nonlinear models improve on a simple trailing-revenue forecast, and
whether one method works equally well across countries. Revenue concentration
and extreme daily amounts may make aggregate results look stronger than results
for sparse countries. Model choice therefore uses per-country validation MAE,
with aggregate and country metrics reported separately.

Ideally we would have transaction timestamps, stable transaction-line IDs,
currency and exchange rates, refund flags, promotion schedules and a reliable
daily completeness marker. We only have dated invoice records, revenue amounts,
country, stream identifiers, view counts and incomplete customer identifiers.
We avoid inventing the missing business context. This is a historical case-study
dataset; the dates do not describe today's revenue.

## Source checks

The official training set contains 815,011 rows in 21 files, November 28, 2017
through July 31, 2019, covering 43 countries. Production contains 252,359 rows
in five files, August 1–December 6, 2019, covering 32 countries. The two periods
do not overlap. The December production file is a partial month.

There are 189,762 missing customer IDs, 28,844 exact duplicate training rows
and three negative prices. The production figures are 53,245, 2,919 and two.
These are measured source properties, not estimated counts. The audit JSON
contains per-file hashes and normalized columns.

We retain duplicate rows because identical invoice lines do not prove accidental
duplication. We retain negative prices as signed adjustments and do not fill
customer IDs. Revenue does not depend on customer ID. We retain the original
invoice text because cleaning it is unnecessary for the current features and
could merge distinct identifiers. Purchases in the EDA mean transaction rows,
not distinct invoices, subscriptions or customers.

## What the plots show

![Training EDA](eda.png)

Training revenue totals 3,914,197.366 source units. The United Kingdom contributes
3,521,513.505, approximately 90%. Aggregate performance therefore reflects the
UK strongly. Daily revenue contains large positive spikes and several negative
adjustment days. A model that extrapolates the latest daily level can react
strongly to those spikes. Full calendar months show higher revenue in late
2018, but fewer than two years of data provide weak evidence for stable annual
seasonality. Partial boundary months should not be compared as full months.

Zero-filled dates assume a complete transaction delivery, including countries
with no activity. The files cannot distinguish genuine inactivity from a missing
delivery. A real service would need an arrival/completeness signal before
releasing a forecast. Customer counts, currency effects and causal drivers are
outside this implementation.

## Experimental design

Five fixed methods are compared: trailing 30-day revenue; simple exponential
smoothing with alpha 0.2 and a flat 30-day projection; Ridge with standardized
features and alpha 10; a 60-tree Random Forest; and 60-step Gradient Boosting.
Smoothing is a fixed heuristic, not an optimized seasonal ETS model.
The small fixed set keeps the work reproducible and limits tuning on little data.

Each of two validation blocks has 60 daily origins. Twenty-nine-day gaps keep
all labels before the following block. Training rows whose targets extend beyond
the day before a block are purged. A final 60-origin test block is held out from
selection. Overlapping 30-day outcomes within a block are correlated, so 60 rows
are not 60 independent experiments. No confidence interval or significance claim
is made. Final deployment training uses all eligible labels in training data.

![Held-out evaluation](model-vs-baseline.png)

The selected aggregate method is fixed-alpha smoothing. It achieved lower mean
validation MAE than the other candidates, but it did **not** beat the naive
baseline in the held-out test: MAE 48,846.73 versus 21,702.62; WAPE 26.74% versus
11.88%. This is a real unfavorable result. We keep the validation-selected choice
to preserve the test's role rather than changing it after seeing test scores.
The chart shows sensitivity to recent revenue spikes. The capstone demonstrates
a functioning workflow; these results do not justify a business claim that the
selected approach improves forecasting accuracy.

`model-comparison.csv` contains every country, model, fold and metric.
`evaluation-predictions.csv` contains the predictions behind the chart.
Production is reserved for chronological replay and is never used for initial
model selection. Weekly refits use only labels that have matured at that time.

## Production replay results

The completed replay made 5,676 successful HTTP predictions across 129 forecast
origins and 44 scopes. There were 19 training events. Of these predictions,
4,356 have complete outcomes and 1,320 remain pending at the final observation
date, December 6, 2019. Complete forecast origins end on November 7.

For `all`, replay MAE is 51,715.70 versus baseline MAE 60,503.07; WAPE is 21.52%
versus 25.17%. This improves on the replay baseline, while the earlier held-out
test showed the opposite result. Both findings matter. Fourteen of the 44 scopes
trigger the worse-than-baseline flag; Germany is one example (MAE 2,159.47 versus
1,207.25). We do not conclude that one approach is consistently superior.

![Production replay](final-replay/production-vs-baseline.png)

The measured prediction-handler p95 latency was about 23.65 ms across the full
replay. This is a sequential local run, excludes network round-trip time and
retraining, and should not be presented as a production capacity benchmark.
The fixed smoothing and naive methods do not learn parameters during refits;
they update their forecasts from the newly available history. The learned
methods are fitted again at each weekly training event.
