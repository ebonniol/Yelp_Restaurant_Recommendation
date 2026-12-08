# Classification prototype handoff

This guide covers prototype integration only. Model selection, fitting,
calibration, evaluation, and the protocols in `docs/FROZEN_PROTOCOL.md` remain
frozen. The separate `Yelp_Restaurant_Recommendation` project is not used.

## Dashboard quick start

Load [fixtures/synthetic_candidate_pools.csv](fixtures/synthetic_candidate_pools.csv)
as UTF-8 CSV. It contains 24 fictional rows across three profiles and uses the
same ten columns as the real export.

```text
profile_label, restaurant_name, business_id, latitude, longitude, categories,
price_level, historical_stars, like_probability, distance_km
```

Group by `profile_label` and key each row within that group by `business_id`.
Use a CSV parser that handles quoted commas in `categories`. Treat a blank
`price_level` as unknown. The fixture provides invented names, IDs, coordinates,
ratings, and probabilities, with distances from `39.9526,-75.1652`. It supports
dashboard ingestion, filtering, and [re-ranking](#selection-and-live-controls)
on its own. For a loader that expects gzip, run the following from the repository
root to create an ignored local copy.

```powershell
python -B -c "from pathlib import Path; import gzip; p=Path('processed_data/synthetic_candidate_pools.csv.gz'); p.parent.mkdir(exist_ok=True); p.write_bytes(gzip.compress(Path('fixtures/synthetic_candidate_pools.csv').read_bytes(), mtime=0))"
```

## Handoff files

All paths are relative to the repository root. The guide, synthetic fixture, and
[replay helper](src/replay_prototype_handoff.py) can go on `classification-final`.

| Original path | Purpose and usage | Sharing status |
|---|---|---|
| `fixtures/synthetic_candidate_pools.csv` | Load directly for dashboard development. | Share with the team |
| `processed_data/prototype_candidate_pools/TESTED_COMMAND.md` | Open for the exact recommendation CLI and expected Top 5. Replay produces a fresh transcript with a command for your archive path. | Local pending authorization |
| `processed_data/prototype_profiles.json` | Pass to `src.export_prototype_pools --profiles`. Contains the exact three user IDs, labels, timestamp, and origin. | Local pending authorization |
| `processed_data/prototype_candidate_pools/candidate_pools.csv.gz` | Load as gzip-compressed UTF-8 CSV for full real-data filtering and re-ranking. | Local pending authorization |
| `processed_data/prototype_candidate_pools/manifest.json` | Compare SHA-256, counts, model, and settings when checking an export. Optional for both inference and dashboard loading. | Local pending authorization |

## Replay the verified real-data run locally

From a `classification-final` checkout with both checkpoints, run the helper with
the same Yelp Academic Dataset release and permission to use it. Point `--raw` to
the extracted directory containing these three files.

- `yelp_academic_dataset_business.json`
- `yelp_academic_dataset_review.json`
- `yelp_academic_dataset_tip.json`

The checkout already supplies the exporter, recommendation CLI, root
`MANIFEST.json`, frozen `results/results.json`, and
`notebooks/data_preparation.ipynb`. Git must be on `PATH` for checkout verification.
The notebook is read as JSON by Python. The runtime requires neither Jupyter
nor precomputed feature files. The checkout and the matching archive contain all
real-data inputs. The verified environment uses Python 3.11.15,
numpy 2.4.6, pandas 3.0.6, scipy 1.17.1, scikit-learn 1.9.1, xgboost 3.2.0,
joblib 1.6.0, and threadpoolctl 3.5.0. Activate that environment and run from the
repository root, replacing the example archive path with your own.

```powershell
python -B -m src.replay_prototype_handoff --raw '../archive'
```

The helper recovers the original three profiles from the archive using the original
selection rules and checks their configuration hash before scoring. It writes
`prototype_profiles.json` under `processed_data/prototype_pool_replay/` and the
other three files under that directory's `prototype_candidate_pools/`. Pass
`--output processed_data/another_replay` to repeat the run in a new directory.
The command uses the frozen 54-feature classifier. It leaves the original files
in the table untouched and can take a few minutes while scanning the local archive.

Expect the original `2021-01-01 00:00:00` snapshot at `39.9526,-75.1652`, with 5,698
`selective_diner`, 5,551 `enthusiastic_frequent_diner`, and 5,683
`balanced_regular_diner` candidates. The transcript uses the selective profile,
Top 5, a 3 km radius, a price cap of 2, and a distance penalty of 0.02. The captured
command paths, runtime, and gzip bytes may vary by environment. Compare the CSV
rows and the transcript's deterministic recommendation fields when checking parity.
The original gzip SHA-256 in the verified environment is
`1d12072b09b7c4808d8e8c6796c044a52c294fe728cae0a36e48d50660a1ffb3`.

## Checkpoints

| File | SHA-256 | Purpose |
|---|---|---|
| `models/baseline.joblib` | `e036412440dec36a02d8078238c135ae3036d26db495fa19401eade455461d09` | Official 78-feature LR pipeline and feature order for `official_frozen` |
| `models/final.joblib` | `67f73422db2c9ecce24de51c0597f03e9815c352ad3e064df2172b84f996122a` | Five frozen comparison models, their feature orders, and fitted sigmoid calibrators; includes selected `history_xgboost` |

The final bundle contains `original_lr_refit` (78 features), `enhanced_lr`,
`gbdt`, and `xgboost` (128 each), and `history_xgboost` (54). The selected prototype
uses `history_xgboost` from `final.joblib`. Keep both files in `models/` because
`src.project verify` checks both, and use `baseline.joblib` for the official LR comparison.

With both checkpoints in `models/` on the private `classification-final` checkout,
run this smoke check from the repository root. Use `python` from your activated
environment, or substitute its executable path.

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

- Keep raw files and executed notebook outputs out of Git and public prototypes.
- The four original real-data files in the handoff table already exist locally.
  Keep them ignored while authorization remains unresolved. If the applicable
  authorization confirms the files, recipients, and transfer method, share those
  exact verified copies through the authorized channel.
- Each teammate should obtain the dataset independently from Yelp and accept the
  applicable terms. That alone should not be treated as permission to transfer the
  derived checkpoints.
- The project owner approved local preparation of `baseline.joblib` and
  `final.joblib` for the private course repository. Yelp authorization is separate.
  Yelp lists `dataset@yelp.com` for agreement questions.
- Use the synthetic fixture for shared dashboard work and keep real inference
  replays in the authorized local environment.

This is a conservative project handoff policy, not legal advice. Public presentation
or publication also requires the review described by the applicable Yelp agreement.
