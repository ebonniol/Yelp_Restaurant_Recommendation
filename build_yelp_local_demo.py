"""Build an offline dashboard from the project's Yelp files and saved model."""
import argparse
import csv
import gzip
import hashlib
import json
import math
import re
from pathlib import Path
import sys


def select_profiles(snapshot):
    """Pick three eligible historical users with low, middle, and high like rates."""
    eligible = snapshot.u.loc[snapshot.active_users()].copy()
    frequent = eligible[eligible.user_review_count >= 25]
    if len(frequent) >= 3:
        eligible = frequent
    if len(eligible) < 3:
        raise SystemExit("The archive has fewer than three eligible active Philadelphia diners.")
    eligible = eligible.sort_index().sort_values("user_like_ratio", kind="stable")
    return [
        ("Selective diner", eligible.index[0]),
        ("Middle-of-the-range diner", eligible.index[len(eligible) // 2]),
        ("High-like-rate diner", eligible.index[-1]),
    ]


def score_profiles(raw, timestamp, origin):
    import joblib
    import pandas as pd

    from src.models import score
    from src.project import artifact, verify
    from src.recommend import Data

    verify()
    as_of = pd.Timestamp(timestamp)
    snapshot = Data(raw, as_of).at(as_of)
    bundle = joblib.load(artifact("final_results/models.joblib"))
    rows = []
    for label, user in select_profiles(snapshot):
        meta, features = snapshot.candidates(user, origin["latitude"], origin["longitude"])
        if meta.empty:
            raise SystemExit(f"No eligible restaurants for {label}.")
        frame = meta[["name", "business_id", "latitude", "longitude", "categories", "distance_km"]].copy()
        frame = frame.rename(columns={"name": "restaurant_name"})
        frame["categories"] = frame["categories"].fillna("")
        frame["like_probability"] = score(features, "history_xgboost", bundle=bundle)
        frame["profile_label"] = label
        rows.extend(frame.to_dict(orient="records"))
        print(f"{label}: {len(frame):,} scored restaurants", flush=True)
    return rows


def score_prepared(repo, inference_dir, origin):
    import joblib
    import numpy as np

    if not (inference_dir / "inference.py").is_file():
        raise SystemExit("--inference-dir must point to the extracted inference branch root.")
    sys.path.insert(0, str(inference_dir.resolve()))
    import inference

    checkpoint = joblib.load(repo / "models" / "baseline.joblib")
    feature_columns = list(checkpoint["feature_columns"])
    if feature_columns != inference.FEATURE_COLUMNS:
        raise SystemExit("The prepared features do not match the saved baseline checkpoint.")
    users = inference.inference_users
    frequent = users[users.user_review_count >= 25]
    if len(frequent) >= 3:
        users = frequent
    if len(users) < 3:
        raise SystemExit("The inference tables have fewer than three eligible diners.")
    users = users.sort_values(["user_like_ratio", "user_id"]).reset_index(drop=True)
    rows = []
    for label, fraction in [
        ("Selective diner", 0.2),
        ("Middle-of-the-range diner", 0.5),
        ("High-like-rate diner", 0.8),
    ]:
        user = users.iloc[round((len(users) - 1) * fraction)]["user_id"]
        meta, features = inference.generate_candidate_features(user)
        coordinates_ok = meta.latitude.between(-90, 90) & meta.longitude.between(-180, 180)
        features = features.loc[coordinates_ok, feature_columns]
        columns = ["name", "business_id", "latitude", "longitude", "categories"]
        frame = meta.loc[coordinates_ok, columns].rename(columns={"name": "restaurant_name"})
        if frame.empty:
            raise SystemExit(f"No eligible restaurants with coordinates for {label}.")
        lat = np.radians(frame.latitude)
        origin_lat = np.radians(origin["latitude"])
        d_lat = lat - origin_lat
        d_lon = np.radians(frame.longitude - origin["longitude"])
        haversine = np.sin(d_lat / 2) ** 2 + np.cos(lat) * np.cos(origin_lat) * np.sin(d_lon / 2) ** 2
        frame["distance_km"] = 2 * 6371.0088 * np.arcsin(np.sqrt(haversine.clip(0, 1)))
        frame["like_probability"] = checkpoint["pipeline"].predict_proba(features)[:, 1]
        frame["categories"] = frame.categories.fillna("")
        frame["profile_label"] = label
        rows.extend(frame.to_dict(orient="records"))
        print(f"{label}: {len(frame):,} scored restaurants", flush=True)
    return rows


def embed(template, origin, rows, profiles=None):
    payload = json.dumps(
        {"origin": origin, "rows": rows, "profiles": profiles or {}},
        allow_nan=False, separators=(",", ":"),
    )
    payload = payload.replace("<", "\\u003c")
    placeholder = re.compile(r'(<script id="local-scored-pools" type="application/json">)null(</script>)')
    result, count = placeholder.subn(lambda match: match[1] + payload + match[2], template)
    if count != 1:
        raise SystemExit("Use the original Yelp_Local_Demo.html as the template.")
    return result


def load_replayed_pools(path):
    manifest_path = path.with_name("manifest.json")
    if not path.is_file() or not manifest_path.is_file():
        raise SystemExit("Use candidate_pools.csv.gz and manifest.json from Steven's real replay output.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("model") != "history_xgboost" or manifest.get("feature_count") != 54:
        raise SystemExit("The manifest does not identify the final 54-feature history_xgboost model.")
    expected_hash = manifest.get("pool_sha256")
    if expected_hash and hashlib.sha256(path.read_bytes()).hexdigest() != expected_hash:
        raise SystemExit("The candidate pool checksum does not match the replay manifest.")
    text_fields = ("profile_label", "restaurant_name", "business_id", "categories")
    number_fields = ("latitude", "longitude", "like_probability", "distance_km")
    rows = []
    with gzip.open(path, "rt", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not set(text_fields + number_fields).issubset(reader.fieldnames or []):
            raise SystemExit("The replay candidate pool is missing required dashboard columns.")
        for entry in reader:
            row = {field: entry[field] or "" for field in text_fields}
            row.update({field: float(entry[field]) for field in number_fields})
            rows.append(row)
    if not rows or len(rows) != manifest.get("rows", len(rows)):
        raise SystemExit("The candidate pool is empty or its row count differs from the manifest.")
    labels = {row["profile_label"] for row in rows}
    fields = ("prior_reviews", "prior_mean_stars", "prior_like_ratio")
    profiles = {}
    for summary in manifest.get("profiles") or []:
        if summary.get("label") not in labels:
            continue
        metrics = {}
        for field in fields:
            value = summary.get(field)
            if type(value) in (int, float) and math.isfinite(value):
                metrics[field] = value
        if metrics:
            profiles[summary["label"]] = metrics
    return manifest["origin"], rows, profiles


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--pools", type=Path, help="Real candidate_pools.csv.gz from Steven’s final-model replay")
    source.add_argument("--raw", type=Path, help="Yelp JSON folder for the final XGBoost model")
    source.add_argument("--inference-dir", type=Path, help="Extracted inference branch folder for the logistic-regression baseline")
    parser.add_argument("--template", type=Path, default=Path(__file__).with_name("Yelp_Local_Demo.html"))
    args = parser.parse_args()
    repo = Path.cwd()
    if not (repo / "src" / "recommend.py").is_file():
        parser.error("Run this from the root of the extracted prototype repository.")
    template = args.template.read_text(encoding="utf-8")
    sys.path.insert(0, str(repo))
    origin = {"latitude": 39.9526, "longitude": -75.1652, "label": "Philadelphia City Hall"}
    profiles = {}
    if args.inference_dir:
        rows = score_prepared(repo, args.inference_dir, origin)
        template = template.replace(
            '"Model-scored historical recommendations"',
            '"Saved logistic-regression baseline · Historical January 2022 snapshot"',
            1,
        )
        filename = "Yelp_Baseline_Demo.html"
    elif args.pools:
        origin, rows, profiles = load_replayed_pools(args.pools)
        print(f"Loaded {len(rows):,} real-model scores from the replay.")
        filename = "Yelp_Model_Demo.html"
    else:
        for dataset in ("business", "review", "tip"):
            name = f"yelp_academic_dataset_{dataset}.json"
            if not (args.raw / name).is_file():
                parser.error(f"Missing {args.raw / name}")
        rows = score_profiles(args.raw, "2021-01-01 00:00:00", origin)
        filename = "Yelp_Model_Demo.html"
    if not args.inference_dir:
        template = template.replace(
            '"Model-scored historical recommendations"',
            '"Final XGBoost model · Historical Yelp recommendations"',
            1,
        )
    folder = repo / "processed_data" / "prototype_candidate_pools"
    folder.mkdir(parents=True, exist_ok=True)
    output = folder / filename
    scratch = output.with_suffix(".html.tmp")
    scratch.write_text(embed(template, origin, rows, profiles), encoding="utf-8")
    scratch.replace(output)
    print(f"Open {output} in your browser.")


if __name__ == "__main__":
    main()
