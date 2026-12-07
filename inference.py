
from pathlib import Path
import json
import numpy as np
import pandas as pd

# Configure data directory
OUT = Path(__file__).resolve().parent / "processed_data"

# Load training configuration
with open(OUT / "dataset_config.json", "r") as f:
    config = json.load(f)

MIN_HISTORY = config["minimum_user_history"]
FEATURE_COLUMNS = config["feature_columns"]
TARGET_COLUMN = config["target_column"]

# Load inference datasets
inference_restaurants = pd.read_csv(
    OUT / "restaurants.csv",
    dtype={"postal_code": "string"}
)

inference_users = pd.read_csv(
    OUT / "user_profiles.csv"
)

inference_history = pd.read_csv(
    OUT / "review_history.csv",
    parse_dates=["date"]
)

# Define feature groups
restaurant_model_features = (
    config["feature_groups"]["Restaurant Attributes"]
    + config["feature_groups"]["Restaurant Categories"]
    + config["feature_groups"]["Restaurant Historical Features"]
)

user_model_features = (
    config["feature_groups"]["User Historical Features"]
)

interaction_model_features = (
    config["feature_groups"][
        "User-Restaurant Interaction Features"
    ]
)

metadata_columns = [
    "business_id",
    "name",
    "address",
    "city",
    "state",
    "postal_code",
    "latitude",
    "longitude",
    "is_open",
    "categories"
]

# Build category masks
matching_category_columns = [
    col for col in
    config["feature_groups"]["Restaurant Categories"]
    if col != "category_other"
]

bit_weights = np.array(
    [1 << i for i in range(len(matching_category_columns))],
    dtype=np.int64
)

category_matrix = inference_restaurants[
    matching_category_columns
].to_numpy(dtype=np.int64)

inference_restaurants["category_mask"] = (
    category_matrix @ bit_weights
)

restaurant_mask_lookup = (
    inference_restaurants
    .set_index("business_id")["category_mask"]
    .to_dict()
)

inference_history["category_mask"] = (
    inference_history["business_id"]
    .map(restaurant_mask_lookup)
    .astype(np.int64)
)



def calculate_interaction_features(
    user_profile,
    user_history,
    candidate_restaurants
):
    """
    Calculate user-restaurant interaction features
    using historical reviews and category masks.

    Parameters
    ----------
    user_profile : pd.Series
        Historical profile of the selected user.

    user_history : pd.DataFrame
        All historical reviews of the selected user.

    candidate_restaurants : pd.DataFrame
        Candidate restaurants with category masks.

    Returns
    -------
    pd.DataFrame
        Five user-restaurant interaction features.
    """

    # Initialize interaction feature dataframe
    interaction_features = pd.DataFrame(
        index=candidate_restaurants.index
    )

    # Extract historical review information
    history_masks = user_history[
        "category_mask"
    ].to_numpy(dtype=np.int64)

    history_stars = user_history[
        "stars"
    ].to_numpy(dtype=float)

    history_likes = user_history[
        TARGET_COLUMN
    ].to_numpy(dtype=float)

    # Extract overall user preferences
    user_avg_stars = user_profile["user_avg_stars"]
    user_like_ratio = user_profile["user_like_ratio"]
    user_avg_price = user_profile["user_avg_price"]

    # Calculate preferences once per unique category mask
    preference_lookup = {}

    unique_masks = candidate_restaurants[
        "category_mask"
    ].unique()

    for mask in unique_masks:

        # Identify historical reviews sharing
        # at least one category with the candidate
        matched = (history_masks & mask) != 0

        review_count = int(matched.sum())

        if review_count > 0:

            avg_stars = history_stars[matched].mean()
            like_ratio = history_likes[matched].mean()
            preference_missing = 0

        else:

            # Fall back to overall user preferences
            avg_stars = user_avg_stars
            like_ratio = user_like_ratio
            preference_missing = 1

        preference_lookup[mask] = {
            "user_cuisine_review_count": review_count,
            "user_cuisine_avg_stars": avg_stars,
            "user_cuisine_like_ratio": like_ratio,
            "cuisine_preference_missing": preference_missing
        }

    # Map category preferences to candidate restaurants
    preference_columns = [
        "user_cuisine_review_count",
        "user_cuisine_avg_stars",
        "user_cuisine_like_ratio",
        "cuisine_preference_missing"
    ]

    for col in preference_columns:

        value_lookup = {
            mask: values[col]
            for mask, values in preference_lookup.items()
        }

        interaction_features[col] = (
            candidate_restaurants["category_mask"]
            .map(value_lookup)
        )

    # Calculate price difference
    interaction_features["price_difference"] = (
        candidate_restaurants["price_level"]
        - user_avg_price
    ).abs()

    # Match training feature order
    interaction_features = interaction_features[
        interaction_model_features
    ]

    return interaction_features


def generate_candidate_features(
    user_id,
    open_only=True,
    exclude_reviewed=True
):
    """
    Generate candidate restaurants and model features
    for an existing user.

    Parameters
    ----------
    user_id : str
        Unique identifier of an eligible user.

    open_only : bool, default=True
        Retain only restaurants marked as open.

    exclude_reviewed : bool, default=True
        Exclude restaurants previously reviewed by the user.

    Returns
    -------
    candidates : pd.DataFrame
        Restaurant metadata for recommendation.

    X_inference : pd.DataFrame
        Model input containing all 78 training features.
    """

    # Retrieve user profile
    matched_users = inference_users[
        inference_users["user_id"] == user_id
    ]

    if matched_users.empty:
        raise ValueError(
            f"User {user_id} is not an eligible user. "
            f"At least {MIN_HISTORY} historical reviews "
            "are required."
        )

    user_profile = matched_users.iloc[0]

    # Retrieve user review history
    user_history = inference_history[
        inference_history["user_id"] == user_id
    ].copy()

    # Validate user history
    if len(user_history) < MIN_HISTORY:
        raise ValueError(
            "Insufficient historical reviews."
        )

    assert len(user_history) == (
        user_profile["user_review_count"]
    )

    # Initialize candidate restaurants
    candidate_restaurants = inference_restaurants.copy()

    # Retain open restaurants
    if open_only:

        candidate_restaurants = candidate_restaurants[
            candidate_restaurants["is_open"] == 1
        ].copy()

    # Exclude previously reviewed restaurants
    if exclude_reviewed:

        reviewed_restaurant_ids = set(
            user_history["business_id"]
        )

        candidate_restaurants = candidate_restaurants[
            ~candidate_restaurants["business_id"].isin(
                reviewed_restaurant_ids
            )
        ].copy()

    # Reset candidate index
    candidate_restaurants = (
        candidate_restaurants.reset_index(drop=True)
    )

    # Handle empty candidate sets
    if candidate_restaurants.empty:

        return (
            candidate_restaurants[metadata_columns].copy(),
            pd.DataFrame(
                columns=FEATURE_COLUMNS,
                dtype=float
            )
        )

    # Extract restaurant model features
    restaurant_inputs = candidate_restaurants[
        restaurant_model_features
    ].copy()

    # Replicate user features across all candidates
    user_inputs = pd.DataFrame(
        {
            col: user_profile[col]
            for col in user_model_features
        },
        index=candidate_restaurants.index
    )

    # Calculate user-restaurant interaction features
    interaction_inputs = calculate_interaction_features(
        user_profile=user_profile,
        user_history=user_history,
        candidate_restaurants=candidate_restaurants
    )

    # Combine all model features
    X_inference = pd.concat(
        [
            restaurant_inputs,
            user_inputs,
            interaction_inputs
        ],
        axis=1
    )

    # Validate feature schema
    assert X_inference.columns.is_unique

    assert set(X_inference.columns) == set(
        FEATURE_COLUMNS
    )

    # Match exact training feature order
    X_inference = X_inference[FEATURE_COLUMNS]

    # Extract restaurant metadata
    candidates = candidate_restaurants[
        metadata_columns
    ].copy()

    # Validate final outputs
    assert len(candidates) == len(X_inference)

    assert candidates.index.equals(X_inference.index)

    assert candidates["business_id"].is_unique

    assert X_inference.columns.tolist() == FEATURE_COLUMNS

    assert X_inference.shape[1] == len(FEATURE_COLUMNS)

    assert all(
        pd.api.types.is_numeric_dtype(X_inference[col])
        for col in FEATURE_COLUMNS
    )

    assert not np.isinf(
        X_inference.to_numpy(dtype=float)
    ).any()

    # Validate candidate filtering
    if open_only:
        assert candidates["is_open"].eq(1).all()

    if exclude_reviewed:
        assert not candidates["business_id"].isin(
            user_history["business_id"]
        ).any()

    return candidates, X_inference
