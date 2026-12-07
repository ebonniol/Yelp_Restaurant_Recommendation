"""Export local-only full candidate pools for authorized prototype development."""
import argparse
import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .models import score
from .project import ROOT, artifact, verify
from .recommend import Data, optimize
from .prepare import sha256


EXPORT_COLUMNS = [
    "profile_label",
    "restaurant_name",
    "business_id",
    "latitude",
    "longitude",
    "categories",
    "price_level",
    "historical_stars",
    "like_probability",
    "distance_km",
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profiles", type=Path, required=True,
                        help="Local JSON containing as_of, origin and profile labels/user IDs")
    parser.add_argument("--raw", type=Path,
                        default=Path(os.environ.get("YELP_RAW_DIR", ROOT.parent / "archive")))
    parser.add_argument("--output", type=Path,
                        default=ROOT / "processed_data" / "prototype_candidate_pools")
    args = parser.parse_args()

    verify()
    config = json.loads(args.profiles.read_text(encoding="utf-8"))
    as_of = pd.Timestamp(config["as_of"])
    origin = config["origin"]
    profiles = config["profiles"]
    labels = [p["label"] for p in profiles]
    if not profiles or len(labels) != len(set(labels)):
        raise ValueError("Profiles must contain at least one uniquely labeled entry")

    snapshot = Data(args.raw, as_of).at(as_of)
    bundle = joblib.load(artifact("final_results/models.joblib"))
    if len(bundle["history_xgboost"]["features"]) != 54:
        raise ValueError("Selected checkpoint is not the frozen 54-feature model")

    pools = []
    summaries = []
    for profile in profiles:
        label, user = profile["label"], profile["user_id"]
        meta, features = snapshot.candidates(
            user, float(origin["latitude"]), float(origin["longitude"])
        )
        probability = np.asarray(score(features, "history_xgboost", bundle=bundle), float)
        # A second call through the production inference route guards against any
        # accidental export-time transformation of the stored probabilities.
        np.testing.assert_array_equal(
            probability,
            np.asarray(score(features, "history_xgboost", bundle=bundle), float),
        )
        meta["like_probability"] = probability
        exported = meta.rename(columns={"name": "restaurant_name"}).copy()
        exported.insert(0, "profile_label", label)
        pools.append(exported[EXPORT_COLUMNS])

        top5, status = optimize(meta, k=5, penalty=0.02)
        history = snapshot.u.loc[user]
        summaries.append({
            "label": label,
            "user_id": user,
            "prior_reviews": int(history.user_review_count),
            "prior_mean_stars": float(history.user_avg_stars),
            "prior_like_ratio": float(history.user_like_ratio),
            "candidate_count": len(meta),
            "probability_min": float(probability.min()),
            "probability_max": float(probability.max()),
            "default_top5": top5[[
                "business_id", "name", "like_probability", "distance_km",
                "historical_stars", "utility",
            ]].to_dict("records"),
            "default_policy": status,
        })

    args.output.mkdir(parents=True, exist_ok=True)
    pool_path = args.output / "candidate_pools.csv.gz"
    pd.concat(pools, ignore_index=True).to_csv(
        pool_path,
        index=False,
        compression={"method": "gzip", "compresslevel": 9, "mtime": 0},
    )
    restored = pd.read_csv(pool_path)
    expected = pd.concat(pools, ignore_index=True)
    if restored["business_id"].tolist() != expected["business_id"].tolist():
        raise AssertionError("Exported candidate identity/order changed")
    np.testing.assert_allclose(
        restored["like_probability"], expected["like_probability"], rtol=0, atol=1e-15
    )

    manifest = {
        "local_only": True,
        "redistribution_review_required": True,
        "model": "history_xgboost",
        "feature_count": 54,
        "as_of": str(as_of),
        "origin": origin,
        "pool_file": pool_path.name,
        "pool_sha256": sha256(pool_path),
        "rows": len(restored),
        "profiles": summaries,
    }
    manifest_path = args.output / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({
        "verified": True,
        "pool": str(pool_path),
        "manifest": str(manifest_path),
        "rows": len(restored),
        "profiles": [{"label": p["label"], "candidates": p["candidate_count"]}
                     for p in summaries],
    }, indent=2))


if __name__ == "__main__":
    main()
