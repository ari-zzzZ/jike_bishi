import argparse
import os
import joblib
import numpy as np
import pandas as pd

from feature_engineering import create_features, transform_label_encoders


def run_inference(data_dir, artifact_dir, output_path):
    test = pd.read_csv(os.path.join(data_dir, "test.csv"))
    user_df = pd.read_csv(os.path.join(data_dir, "user_feature.csv"))
    episode_df = pd.read_csv(os.path.join(data_dir, "episode_feature.csv"))

    preprocess = joblib.load(os.path.join(artifact_dir, "preprocess.pkl"))
    models = joblib.load(os.path.join(artifact_dir, "lgbm_models.pkl"))

    test_fe = create_features(test, user_df, episode_df)
    test_fe = transform_label_encoders(test_fe, preprocess["encoders"])

    for c, med in preprocess["num_fill"].items():
        if c in test_fe.columns:
            test_fe[c] = test_fe[c].fillna(med)

    X_test = test_fe[preprocess["feature_cols"]]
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
