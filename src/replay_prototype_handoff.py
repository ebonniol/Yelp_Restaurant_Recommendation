"""Recreate the verified prototype inputs and outputs in a new local directory."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from .project import ROOT, canonical, verify
from .recommend import Data


AS_OF = "2021-01-01 00:00:00"
ORIGIN = {"latitude": 39.9526, "longitude": -75.1652, "label": "Philadelphia City Hall"}
ORIGINAL_CONFIG_SHA256 = "5be7147d52fb9fdc593e9287d26cb087d5ffa29f8c994d58811c7845db350ff8"


def original_profiles(raw):
    """Repeat the original outcome-independent selection on the same Yelp release."""
    snapshot = Data(raw, AS_OF).at(AS_OF)
    active = snapshot.u.loc[snapshot.active_users()]
    count, likes, price = active.user_review_count, active.user_like_ratio, active.user_avg_price
    groups = (
        ("selective_diner", "selective_budget", count.between(10, 30) & (likes < .5) & (price < 2.1)),
        ("enthusiastic_frequent_diner", "enthusiastic_frequent", (count >= 75) & (likes >= .8)),
        ("balanced_regular_diner", "balanced_regular", count.between(20, 60) & likes.between(.6, .75)),
    )
    profiles = []
    for label, salt, mask in groups:
        matching_users = active.index[mask]
        if matching_users.empty:
            raise ValueError(f"No eligible users for {label}. Check the Yelp dataset release.")
        user = min(matching_users, key=lambda uid: hashlib.sha256(
            f"{salt}|{AS_OF}|{uid}".encode("utf-8")
        ).hexdigest())
        profiles.append({"label": label, "user_id": user})
    return {"as_of": AS_OF, "origin": ORIGIN, "profiles": profiles}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True, help="Authorized Yelp JSON directory")
    parser.add_argument("--output", type=Path, default=ROOT / "processed_data/prototype_pool_replay",
                        help="New directory under the repository's ignored processed_data directory")
    args = parser.parse_args()
    output = args.output.resolve()
    local_data = ROOT / "processed_data"
    if local_data not in output.parents:
        parser.error("--output must be a new subdirectory under processed_data")
    if output.exists():
        parser.error("--output already exists. Choose a new ignored output directory.")
    raw = args.raw.resolve()
    for kind in ("business", "review", "tip"):
        path = raw / f"yelp_academic_dataset_{kind}.json"
        if not path.is_file():
            parser.error(f"Missing archive file: {path}")

    verify()
    print("Recovering original demo profiles from the local archive.", flush=True)
    config = original_profiles(raw)
    if canonical(config) != ORIGINAL_CONFIG_SHA256:
        parser.error("The archive did not reproduce the original profiles. Check the Yelp dataset release.")
    output.mkdir(parents=True)
    profiles_file = output / "prototype_profiles.json"
    profiles_file.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8", newline="\n")
    pool_dir = output / "prototype_candidate_pools"
    python = [sys.executable, "-B", "-m"]
    subprocess.run([*python, "src.export_prototype_pools", "--profiles", str(profiles_file),
                    "--raw", str(raw), "--output", str(pool_dir)], cwd=ROOT, check=True)

    recommendation = ["src.recommend", "--raw", str(raw), "--user", config["profiles"][0]["user_id"],
                      "--as-of", AS_OF, "--latitude", str(ORIGIN["latitude"]),
                      "--longitude", str(ORIGIN["longitude"]), "--k", "5", "--radius", "3",
                      "--max-price", "2", "--penalty", "0.02"]
    result = subprocess.run([*python, *recommendation], cwd=ROOT, check=True, stdout=subprocess.PIPE,
                            text=True, encoding="utf-8", env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    command = "python -B -m " + " ".join(
        "'" + arg.replace("'", "''") + "'" if i in (2, 4, 6) else arg
        for i, arg in enumerate(recommendation)
    )
    transcript = pool_dir / "TESTED_COMMAND.md"
    transcript.write_text(
        "# Local-only tested recommendation example\n\n"
        "This file contains real Yelp-derived identifiers and results.\n\n"
        "Run from the repository root with the prototype environment active.\n\n"
        f"```powershell\n{command}\n```\n\n"
        "The following output was captured from this local replay. Elapsed time varies.\n\n"
        f"```text\n{result.stdout.rstrip()}\n```\n",
        encoding="utf-8", newline="\n",
    )
    print(f"Local replay complete: {output}", flush=True)


if __name__ == "__main__":
    main()
