# Philadelphia restaurant recommender handoff

INDENG 242A final project · Dashboard, presentation, and report

## Which HTML should I use?

| File | Use it for |
| --- | --- |
| [`Yelp_Local_Demo.html`](Yelp_Local_Demo.html) | **Edit the dashboard.** This is the source template checked into the `prototype` branch. Opening it directly gives a fictional preview that can be used to check layout and controls. |
| `Yelp_Model_Demo.html` | **Present, grade, or review the real-data demo.** This is the standalone build with the actual final XGBoost predictions and the offline map embedded. Open it directly in a browser. |

The builder generates `Yelp_Model_Demo.html` at `processed_data/prototype_candidate_pools/Yelp_Model_Demo.html`. Git ignores `processed_data/`, so a normal checkout of `prototype` shows the template and builder. Download the generated page from the team’s approved handoff location or build it locally with the steps below.

## Open the demo

Double-click the generated **`Yelp_Model_Demo.html`**. It works offline in a browser, including on the presentation laptop. Opening it requires no server, repository checkout, Python, CSV upload, or model rerun.

Look for **“Final XGBoost model · Historical Yelp recommendations”** under the filters. The current export loaded **16,932 scored candidates across three historical profiles**:

| Diner profile | Candidates in the export |
| --- | ---: |
| Selective diner | 5,698 |
| Enthusiastic frequent diner | 5,551 |
| Balanced regular diner | 5,683 |


## How the pieces fit together

| File or location | Role |
| --- | --- |
| [`prototype` branch](https://github.com/xishiqibao/Yelp_Restaurant_Recommendation/tree/prototype) | Dashboard source. The two files below are at the repo root. |
| [`Yelp_Local_Demo.html`](Yelp_Local_Demo.html) | Template that supplies the HTML, CSS, JavaScript, and bundled map to the builder. |
| [`build_yelp_local_demo.py`](build_yelp_local_demo.py) | Reads and validates a scored export, then embeds it in the template. |
| `candidate_pools.csv.gz` and sibling `manifest.json` | The replay export. Keep the files together. The manifest identifies the model and origin and records the pool checksum and row count. The root `MANIFEST.json` serves a separate repository verification purpose. |
| `processed_data/prototype_candidate_pools/Yelp_Model_Demo.html` | Generated, standalone page for the presenter or grader. |
| `classification-final` branch | Final model checkpoint and replay code. The replay runs inference on the raw Yelp archive and exports the scored candidates. |

The model team scored eligible Philadelphia restaurants using the calibrated **54-feature `history_xgboost`** checkpoint. The dashboard browser code uses those saved predictions to filter and rank candidates instantly. **Predicted like** is the model’s estimated probability of a 4- or 5-star rating, conditional on a review being written.

The diner dropdown selects one pool. The specialty dropdown is populated from category tags in the selected pool, which is why the real export has more options than the fictional preview. The distance slider then changes the ranking using:

```text
rank score = (100 × like_probability) − (distance penalty in points/km × distance_km)
```

At 6 points/km, a restaurant 1 km farther away needs 6 additional percentage points of predicted like to draw even. The displayed predicted-like probability stays fixed as the slider moves. The same Top 5 drives the list and pins. If a filter leaves fewer than five candidates, the dashboard shows the available matches. Ties break by predicted like descending, distance ascending, then business ID ascending.

The diamond on the offline map marks the export’s starting point, **Philadelphia City Hall** in the current demo. Drag to pan, scroll or use **+ / −** to zoom, and click a row or pin to open the restaurant details. **Fit recommendations** resets the view to the starting point and current results. The streets, parks, and water layers are bundled from City of Philadelphia open data, with attribution on the map.

## Presentation and report

### A short demo sequence

1. Open the final HTML with **Selective diner**, **All specialties**, and the distance penalty at **0**. Show that the list and numbered pins match, and click a result to open its details.
2. Raise the penalty to **6 points/km** while keeping the profile and specialty fixed. Compare which restaurants move up and how far they are from City Hall. Point out that the model’s probabilities stay fixed while the ranking changes.
3. Switch profiles or select a specialty. Use **Fit recommendations** to bring the updated results and City Hall into view again.

### Historical evaluation for the report

The dashboard presents the live recommendations and map. For benchmarking, use the saved results to compare ranking strategies across historical queries. The evaluation includes balanced ranking, highest predicted like, nearest, highest historical rating, and logistic regression. It reports average predicted like, average straight-line distance, and list fill (the share of requested recommendation slots filled). Observed recall is available for the positive-review replay cohort and measures how often a recorded future positive was retrieved.

A useful report example is the **City Hall audit, 3 km radius, 2 points/km** across **340 evaluated queries**. Relative to ranking by predicted like alone, the balanced policy lowered average straight-line distance from **1.87 km to 0.80 km**, while average predicted like went from **92.5% to 91.9%**. This quantifies the model’s estimated preference–distance trade-off. Use [`results/results.json`](results/results.json), [`docs/REPORT.md`](docs/REPORT.md), and [`docs/FROZEN_PROTOCOL.md`](docs/FROZEN_PROTOCOL.md) for evaluation methods and model claims.

### Limitations to mention

- The live demo covers three historical profiles and the exported candidates at a fixed starting point. It uses a historical Yelp snapshot as of **January 1, 2021**. Restaurant operations, attributes, and availability may have changed.
- Predicted like estimates a positive **review rating**. It does not measure a person’s probability of visiting or actual satisfaction after following a recommendation. Historical recall reflects recorded positive reviews, with unreviewed alternatives remaining unknown.
- The distance penalty uses straight-line distance. The map provides geographic context and does not compute walking, driving, or transit routes.
- Specialty tags are historical Yelp categories. They are useful for filtering and should not be treated as dietary or allergen guarantees.

## Rebuild or update

Use the root of a checkout on the `prototype` branch. Obtain the approved scored export and keep the pool compressed with its matching `manifest.json` beside it. Use a regular Python installation on Windows. This build route uses the Python standard library.

```powershell
$pool = "C:\path\to\approved-export\candidate_pools.csv.gz"
python .\build_yelp_local_demo.py --pools $pool
if ($LASTEXITCODE -eq 0) {
    Start-Process ".\processed_data\prototype_candidate_pools\Yelp_Model_Demo.html"
}
```

On macOS or Linux, use `python3 ./build_yelp_local_demo.py --pools "/path/to/approved-export/candidate_pools.csv.gz"` and open the generated HTML in a browser. A successful build reports the number of scores it loaded. The builder checks for the expected `history_xgboost` model and 54 features, required columns, and the manifest’s row count and SHA-256 checksum when supplied.

| What changes | What to update |
| --- | --- |
| Design, wording, map styling, or a browser ranking control | Edit `Yelp_Local_Demo.html`, then rebuild using the same scored export. |
| Scores from the same model and feature schema, or a new set of scored profiles | Obtain a new export and its matching manifest, then rebuild. Profile labels are read from the pool. |
| Model identity or feature schema | Coordinate a new export and update the builder’s validation and model label. Regenerate the saved evaluation results if the report should represent the new model or policy. |
| Starting location | Recompute candidate distances for that origin and regenerate the matching export and manifest. Moving the map view leaves the ranking origin fixed. |

If the scored export is unavailable, use [`PROTOTYPE_GUIDE.md`](PROTOTYPE_GUIDE.md) on `classification-final` for the model environment and raw-data requirements. Steven’s replay uses the saved checkpoint and the Yelp business, review, and tip JSON files:

```powershell
# From the root of the classification-final checkout, using its model environment.
python -B -m src.replay_prototype_handoff --raw "C:\path\to\yelp-archive"
```

The prepared `inference_dataset_preparation` tables support the logistic-regression baseline. Use the replay export for the final XGBoost presentation.

## Publish the handoff

Commit this guide alongside `Yelp_Local_Demo.html` and `build_yelp_local_demo.py` on `prototype`. Keep the virtual environment, extracted branch copies, raw data, and generated real-data HTML out of the source commit. The generated HTML contains the scored candidate data, so follow the redistribution instructions in `PROTOTYPE_GUIDE.md` and use an approved private location for that handoff.

On the presentation laptop, open the downloaded standalone HTML and verify the final-model label, profile dropdown, Top 5, and map before presenting.
