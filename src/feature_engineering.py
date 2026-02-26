# feature_engineering.py
import numpy as np
import pandas as pd


def create_features(base_df, user_df, episode_df):
    df = base_df.merge(user_df, on="uid", how="left")
    df = df.merge(episode_df, on="episode_id", how="left")

    # duration features
    df["duration"] = pd.to_numeric(df["duration"], errors="coerce").fillna(0)
    df["duration_min"] = df["duration"] / 60000.0
    df["log_duration"] = np.log1p(df["duration_min"])

    # date features
    rg_date = pd.to_datetime(df["rg_date"], errors="coerce")
    exp_date = pd.to_datetime(df["exp_date"], errors="coerce")
    df["rg_year"] = rg_date.dt.year
    df["rg_month"] = rg_date.dt.month
    df["rg_dayofweek"] = rg_date.dt.dayofweek
    df["membership_days"] = (exp_date - rg_date).dt.days

    # multi-value text features
    for col in ["category_ids", "host", "producer", "writer"]:
        s = df[col].fillna("").astype(str)
        df[f"{col}_cnt"] = s.map(lambda x: 0 if x == "" else x.count("|") + 1)
        df[f"{col}_nchar"] = s.str.len()

    # raw dates are no longer needed after extraction
    df = df.drop(columns=["rg_date", "exp_date"])

    return df


def fit_label_encoders(train_df, cat_cols):
    encoders = {}
    for col in cat_cols:
        vals = train_df[col].fillna("unknown").astype(str).unique()
        encoders[col] = {v: i for i, v in enumerate(vals)}
    return encoders


def transform_label_encoders(df, encoders):
    for col, mapping in encoders.items():
        df[col] = (
            df[col]
            .fillna("unknown")
            .astype(str)
            .map(lambda x: mapping.get(x, -1))
            .astype(int)
        )
    return df
