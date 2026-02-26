import argparse
import os
import joblib
import numpy as np
import pandas as pd

from feature_engineering import create_features, apply_frequency_maps


def apply_global_stats(df, stat_maps):
    df = df.copy()
    global_mean = stat_maps["global_mean"]

    df["user_play_cnt"] = df["uid"].map(stat_maps["user_cnt"]).fillna(0)
    df["episode_play_cnt"] = df["episode_id"].map(stat_maps["episode_cnt"]).fillna(0)

    for key in ["tab", "scene", "entrance"]:
        col = f"{key}_name" if key != "entrance" else "entrance_type"
        if key == "tab":
            col = "tab_name"
        elif key == "scene":
            col = "scene_name"
        df[f"{key}_label_rate"] = df[col].map(stat_maps[f"{key}_label_rate"]).fillna(global_mean)
        df[f"{key}_cnt"] = df[col].map(stat_maps[f"{key}_cnt"]).fillna(0)

    combo = df["tab_name"].astype(str) + "_" + df["scene_name"].astype(str)
    df["tab_scene_label_rate"] = combo.map(stat_maps["tab_scene_label_rate"]).fillna(global_mean)
    df["tab_scene_cnt"] = combo.map(stat_maps["tab_scene_cnt"]).fillna(0)

    return df


def run_inference(data_dir, artifact_dir, output_path):
    test = pd.read_csv(os.path.join(data_dir, "test.csv"))
    user_df = pd.read_csv(os.path.join(data_dir, "user_feature.csv"))
    episode_df = pd.read_csv(os.path.join(data_dir, "episode_feature.csv"))
    episode_additional_df = pd.read_csv(os.path.join(data_dir, "episode_additional.csv"))

    preprocess = joblib.load(os.path.join(artifact_dir, "preprocess.pkl"))
    models = joblib.load(os.path.join(artifact_dir, "catboost_models.pkl"))

    test_fe = create_features(test, user_df, episode_df, episode_additional_df)

    test_fe = apply_frequency_maps(test_fe, preprocess["freq_maps"])

    for c in preprocess["cat_cols"]:
        if c in test_fe.columns:
            test_fe[c] = test_fe[c].fillna("unknown").astype(str)

    for c, med in preprocess["num_fill"].items():
        if c in test_fe.columns:
            test_fe[c] = test_fe[c].fillna(med)

    test_fe = apply_global_stats(test_fe, preprocess["stat_maps"])

    all_feature_cols = preprocess["feature_cols"] + preprocess["stat_cols"]
    X_test = test_fe[all_feature_cols]

    pred = np.zeros(len(X_test))
    for model in models:
        pred += model.predict_proba(X_test)[:, 1] / len(models)

    submission = pd.DataFrame({"id": test["id"], "label": pred})
    submission.to_csv(output_path, index=False)
    print(f"Saved {output_path}")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--artifact-dir", default="artifacts")
    parser.add_argument("--output", default="result.csv")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_inference(args.data_dir, args.artifact_dir, args.output)
