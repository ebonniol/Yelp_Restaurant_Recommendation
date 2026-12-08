# Classification prototype handoff

This guide covers prototype integration only. Model selection, fitting,
calibration, evaluation, and the protocols in `docs/FROZEN_PROTOCOL.md` remain
frozen. The separate `Yelp_Restaurant_Recommendation` project is not used.

## Verified local artifacts

The selected route is the calibrated 54-feature `history_xgboost` classifier in
`models/final.joblib`. On 2026-12-07, the repository integrity check, synthetic
tests, a real `src.recommend` query, and full-pool export were run with:

```text
Python             3.11.15
numpy              2.4.6
pandas             3.0.6
scipy              1.17.1
scikit-learn       1.9.1
xgboost             3.2.0
joblib              1.6.0
threadpoolctl       3.5.0
```

Use exact versions where possible: joblib/pickle compatibility is not guaranteed
across library versions. No notebook or Jupyter installation is needed for the
command-line prototype.

The tested real-data example is intentionally local-only because it contains Yelp
identifiers and business records:

```text
processed_data/prototype_candidate_pools/TESTED_COMMAND.md
```

It records a complete `python -m src.recommend` command, an eligible user, the
fixed `2021-01-01 00:00:00` timestamp, Philadelphia City Hall origin
`39.9526,-75.1652`, radius/price/penalty settings, and the deterministic Top 5.
Only the runtime-seconds field varies. Do not copy that file into Git or a public
prototype without permission.

Three local full pools were also generated at that timestamp and origin:

```text
processed_data/prototype_profiles.json
processed_data/prototype_candidate_pools/candidate_pools.csv.gz
processed_data/prototype_candidate_pools/manifest.json
```

The profiles are labeled `selective_diner`, `enthusiastic_frequent_diner`, and
`balanced_regular_diner`. Their pools contain 5,698, 5,551, and 5,683 eligible
restaurants (16,932 rows total). The compressed CSV has these columns:

```text
profile_label, restaurant_name, business_id, latitude, longitude, categories,
price_level, historical_stars, like_probability, distance_km
```

`src.export_prototype_pools` scored the pools through the production inference
function, called it a second time to require identical probability arrays, wrote
the CSV, re-read it, and verified candidate identity/order and probabilities to
`1e-15`. The local manifest includes the file SHA-256, probability ranges,
profile history summaries, and default Top-5 outputs.

## Portable layout and commands

The recommendation path needs only the business, review, and tip JSONL files from
the same Yelp Academic Dataset release. User and check-in files are not read.

```text
INDENG242/
|-- archive/
|   |-- Dataset_User_Agreement.pdf
|   |-- yelp_academic_dataset_business.json
|   |-- yelp_academic_dataset_review.json
|   `-- yelp_academic_dataset_tip.json
`-- Yelp_Classification/
    |-- models/
    |   |-- baseline.joblib
    |   `-- final.joblib
    |-- notebooks/data_preparation.ipynb
    |-- results/results.json
    |-- src/
    `-- processed_data/                 # ignored; local-only generated files
```

From the repository root, verify the source/checkpoints and run tests:

```powershell
& 'D:/CondaEnvs/image_recognition/python.exe' -B -m src.project verify
& 'D:/CondaEnvs/image_recognition/python.exe' -B -m unittest discover -s tests -v
```

Regenerate the local pools after creating an equivalent local profiles JSON:

```powershell
& 'D:/CondaEnvs/image_recognition/python.exe' -B -m src.export_prototype_pools `
  --profiles processed_data/prototype_profiles.json `
  --raw 'D:/Code - VScode/INDENG242/archive'
```

The profiles file schema is:

```json
{
  "as_of": "2021-01-01 00:00:00",
  "origin": {"latitude": 39.9526, "longitude": -75.1652, "label": "demo origin"},
  "profiles": [{"label": "local_demo_label", "user_id": "authorized_local_id"}]
}
```

The example labels above are schema examples, not tested Yelp records. Eligible
users need at least ten strictly earlier local restaurant reviews. The frozen model
supports archival queries from `2019-02-10 21:58:55` through `2022-01-19` only.

## Checkpoints

| File | SHA-256 | Purpose |
|---|---|---|
| `models/baseline.joblib` | `e036412440dec36a02d8078238c135ae3036d26db495fa19401eade455461d09` | Official 78-feature LR pipeline and feature order for `official_frozen` |
| `models/final.joblib` | `67f73422db2c9ecce24de51c0597f03e9815c352ad3e064df2172b84f996122a` | Five frozen comparison models, their feature orders, and fitted sigmoid calibrators; includes selected `history_xgboost` |

The final bundle contains `original_lr_refit` (78 features), `enhanced_lr`,
`gbdt`, and `xgboost` (128 each), and `history_xgboost` (54). The selected prototype
uses `history_xgboost` from `final.joblib`. Keep both files in `models/` because
`src.project verify` checks both, and use `baseline.joblib` for the official LR comparison.

Once the project owner makes the checkpoints available on the private
`classification-final` branch, check out that branch and run this smoke check
from the repository root with the environment versions above. Use `python` from
your activated environment, or substitute its executable path.

```powershell
python -B -m src.project verify
python -B -c "import joblib; baseline = joblib.load('models/baseline.joblib'); final = joblib.load('models/final.joblib'); print(len(baseline['feature_columns']), len(final['history_xgboost']['features']))"
```

The second command prints `78 54`. Both commands work without the raw archive.
For predictions on prepared features, use `src.models.score(frame, 'official_frozen')`
or `src.models.score(frame, 'history_xgboost')`. The `src.recommend` command also
uses the saved checkpoints and reads the authorized local archive to build features.

Historical reconstruction requires the same authorized Yelp release, temporal
feature reconstruction, the frozen fit/calibration
windows, exact package versions and seed 242, plus the archived historical fitting
drivers. Recreating them would be a separately authorized reproduction exercise,
not part of this handoff. The external backup paths recorded in `MANIFEST.json` and
`README.md` were not present on this machine on 2026-12-07, so they must be located
before claiming that the historical drivers can be recovered from backup.

For a controlled reproduction, `baseline.joblib` must rebuild the 153,907-row
development table, split at `2017-05-28 18:53:34`, fit the 78-feature median-fill /
standardize / L2 logistic pipeline on the earlier 123,125 rows, and serialize the
pipeline, feature order, and cutoff. `final.joblib` must fit the five recorded routes
on the 145,524 rows before `2018-09-01`, fit only the selected sigmoid calibrators on
the disjoint 8,383-row interval ending `2019-02-10 21:58:55`, and serialize each
model, calibrator, and exact feature order. The recipes are recoverable from
`src.models.fixed_models()` and `results/results.json`; the historical driver is
still required to reproduce the original procedure and bundle schema confidently.

## Candidate and scoring contract

For a query `(user, as_of, latitude, longitude)`:

- The user must have at least ten strictly earlier Philadelphia restaurant
  reviews. Same-timestamp and later reviews/tips are excluded.
- Candidates are Philadelphia businesses tagged `Restaurants` with a strictly
  earlier local review, valid coordinates, and no strictly earlier review by that
  user at any rating. Every eligible candidate is scored; there is no retrieval
  sampling.
- Default eligibility does not use snapshot `is_open`. `--snapshot-open-only` is
  an explicit archival sensitivity, not evidence of current availability.
- Distance is great-circle/Haversine distance in kilometers with Earth radius
  `6371.0088 km`.
- `--radius R` keeps `distance_km <= R`. `--max-price P` accepts tiers 1--4 and
  excludes unknown prices. Without a price cap, unknown prices remain eligible.
- Included categories use case-insensitive exact comma-separated tags and ANY
  match; excluded categories require NONE of the supplied tags. Category labels
  are not dietary or allergen guarantees.
- Static attribute/category/price missingness follows the notebook encodings.
  History counts without prior events become zero (and log counts use `log1p`);
  unavailable rates/means remain `NaN` for native XGBoost missing handling.
  Smoothed history features use strength 20 and causal global priors.
- The selected model does not use category, price, or static restaurant attributes;
  those exported fields are for UI filtering/display. Its calibrated probability is
  the chance of a 4/5-star rating conditional on an observed review, not a visit or
  click probability.

Historical displayed rating is causal strength-20 smoothing:

```text
historical_stars = (prior_review_count * prior_mean_stars
                    + 20 * causal_global_star_prior)
                   / (prior_review_count + 20)
```

## Selection and live controls

The default balanced item utility is:

```text
utility_i = like_probability_i - distance_penalty * distance_km_i
```

The default penalty is `0.02`, so one additional kilometer costs 0.02 probability
(two percentage points). After hard filters, the uncoupled Top 5 is the exact
cardinality optimum. Ordering is utility descending, probability descending,
distance ascending, then business ID ascending. If fewer than five items remain,
the result is explicitly short; constraints are never relaxed.

Comparison modes use the identical filtered pool:

- personalized: descending `like_probability`;
- nearest: ascending `distance_km`;
- highest rated: descending `historical_stars`;
- balanced: descending `like_probability - penalty * distance_km`.

Optional list coupling uses the existing binary MILP. It can require a minimum
number of broad category families, add `coverage_bonus` per covered family, and
retain at least `retention` times the sum of the probability-only Top-K. It selects
exactly `min(K, N)`, uses a three-second default limit, validates incumbents, and
returns no fabricated list when infeasible or unfinished.

The UI should load one scored pool into memory once. Changing the distance penalty
only requires recomputing utility and sorting. Changing radius, price, or category
preferences requires filtering the same rows and sorting again. Changing the origin
requires recomputing Haversine distance from the exported coordinates, not model
inference. Rerun classification only when user, as-of time, candidate universe, or
model changes. This supports a live slider and fair personalized/nearest/rating
comparisons without rescanning raw Yelp files.

## Redistribution boundary

The local archive includes Yelp terms dated 2021-02-16. Yelp's currently published
[Dataset Terms of Use (2023-07-07)](https://s3-media0.fl.yelpcdn.com/assets/srv0/engineering_pages/f64cb2d3efcc/assets/vendor/Dataset_User_Agreement.pdf)
state that the license is academic, non-sublicensable and non-transferable; restrict
display/distribution and making Data available to third parties; and state that
derived works remain Yelp property. Academic-publication exceptions do not clearly
authorize shipping row-level candidate pools or fitted checkpoints. Anonymizing IDs
alone does not remove this issue.

Therefore:

- Keep raw files, the local profiles file, tested output, candidate pools, and
  executed notebook outputs out of Git and public prototypes.
- Each teammate should obtain the dataset independently from Yelp and accept the
  applicable terms. That alone should not be treated as permission to transfer the
  derived checkpoints.
- The project owner approved local preparation of `baseline.joblib` and
  `final.joblib` for the private course repository. Yelp authorization is separate.
  Yelp lists `dataset@yelp.com` for agreement questions.
- Without that clearance, run the prototype/export in the authorized local
  environment and use locally regenerated files only. For UI work outside that
  environment, use clearly fictional synthetic businesses, IDs, coordinates and
  probabilities—not anonymized Yelp rows.

This is a conservative project handoff policy, not legal advice. Public presentation
or publication also requires the review described by the applicable Yelp agreement.
