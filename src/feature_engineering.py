# feature_engineering.py
import numpy as np
import pandas as pd


def _safe_token_count(series):
    s = series.fillna("").astype(str)
    return s.map(lambda x: 0 if x == "" else x.count("|") + 1)


def create_features(base_df, user_df, episode_df, episode_additional_df=None):
    df = base_df.merge(user_df, on="uid", how="left")
    df = df.merge(episode_df, on="episode_id", how="left")
    if episode_additional_df is not None:
        df = df.merge(episode_additional_df, on="episode_id", how="left")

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
    df["membership_days"] = df["membership_days"].clip(lower=-3650, upper=3650)
    df["is_membership_negative"] = (df["membership_days"] < 0).astype(int)

    # multi-value text features
    for col in ["category_ids", "host", "producer", "writer"]:
        s = df[col].fillna("").astype(str)
        df[f"{col}_cnt"] = _safe_token_count(s)
        df[f"{col}_nchar"] = s.str.len()
        df[f"{col}_first"] = s.map(lambda x: x.split("|")[0] if x else "unknown")

    # additional episode info
    if "title" in df.columns:
        title = df["title"].fillna("").astype(str)
        df["title_len"] = title.str.len()
        df["title_word_cnt"] = title.str.split().str.len().fillna(0)
        df["title_has_digit"] = title.str.contains(r"\d", regex=True).astype(int)
        df["title_has_question"] = title.str.contains(r"\?", regex=True).astype(int)
        df["title_has_exclaim"] = title.str.contains(r"!", regex=False).astype(int)

    if "uuid" in df.columns:
        df["uuid"] = df["uuid"].fillna("unknown").astype(str)
        df["uuid_missing"] = (df["uuid"] == "unknown").astype(int)

    # raw dates are no longer needed after extraction
    df = df.drop(columns=["rg_date", "exp_date"], errors="ignore")

    return df


def build_frequency_maps(df, cols):
    maps = {}
    for col in cols:
        if col in df.columns:
            vc = df[col].fillna("unknown").astype(str).value_counts(dropna=False)
            maps[col] = vc.to_dict()
    return maps


def apply_frequency_maps(df, freq_maps):
    df = df.copy()
    for col, mapping in freq_maps.items():
        if col in df.columns:
            mapped = df[col].fillna("unknown").astype(str).map(mapping).fillna(0.0).astype(float)
            df[f"{col}_freq"] = mapped
            df[f"{col}_freq_log"] = np.log1p(mapped)
    return df
