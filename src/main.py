import argparse
import os
import json
import joblib
import numpy as np
import pandas as pd

from feature_engineering import create_features, build_frequency_maps, apply_frequency_maps
from train import train_model


DATA_DIR = "data"
ARTIFACT_DIR = "artifacts"


def build_global_stat_maps(train_fe, y):
    out = {}
    global_mean = float(y.mean())

    out["global_mean"] = global_mean
    out["user_cnt"] = train_fe.groupby("uid")["episode_id"].count().to_dict()
    out["episode_cnt"] = train_fe.groupby("episode_id")["uid"].count().to_dict()

    for col, prefix in [
        ("tab_name", "tab"),
        ("scene_name", "scene"),
        ("entrance_type", "entrance"),
    ]:
        tmp = pd.DataFrame({col: train_fe[col], "label": y.values})
        stats = tmp.groupby(col)["label"].agg(["mean", "count"])
        out[f"{prefix}_label_rate"] = stats["mean"].to_dict()
        out[f"{prefix}_cnt"] = stats["count"].to_dict()

    combo = train_fe["tab_name"].astype(str) + "_" + train_fe["scene_name"].astype(str)
    combo_df = pd.DataFrame({"tab_scene_combo": combo, "label": y.values})
    combo_stats = combo_df.groupby("tab_scene_combo")["label"].agg(["mean", "count"])
    out["tab_scene_label_rate"] = combo_stats["mean"].to_dict()
    out["tab_scene_cnt"] = combo_stats["count"].to_dict()

    return out


def save_bad_case_artifacts(train_df, y, oof, output_dir):
    y_true = y.astype(int).values
    pred = np.asarray(oof)
    pred_label = (pred >= 0.5).astype(int)

    report = train_df[["uid", "episode_id", "tab_name", "scene_name", "entrance_type"]].copy()
    report["label"] = y_true
    report["pred"] = pred
    report["pred_label"] = pred_label
    report["abs_error"] = np.abs(report["label"] - report["pred"])

    report["error_type"] = "correct"
    report.loc[(report["label"] == 1) & (report["pred_label"] == 0), "error_type"] = "fn"
    report.loc[(report["label"] == 0) & (report["pred_label"] == 1), "error_type"] = "fp"

    report.to_csv(os.path.join(output_dir, "oof_predictions.csv"), index=False)

    bad_only = report[report["error_type"] != "correct"].copy()
    bad_only["wrong_confidence"] = np.where(
        bad_only["error_type"] == "fp",
        bad_only["pred"],
        1.0 - bad_only["pred"],
    )
    bad_only = bad_only.sort_values("wrong_confidence", ascending=False)
    bad_only.to_csv(os.path.join(output_dir, "bad_cases.csv"), index=False)

    segment_cols = [
        "tab_name",
        "scene_name",
        "entrance_type",
    ]
    seg_frames = []
    for col in segment_cols:
        seg = report.groupby(col).agg(
            samples=("label", "count"),
            label_rate=("label", "mean"),
            pred_rate=("pred", "mean"),
            error_rate=("error_type", lambda s: (s != "correct").mean()),
            fn_rate=("error_type", lambda s: (s == "fn").mean()),
            fp_rate=("error_type", lambda s: (s == "fp").mean()),
        ).reset_index()
        seg = seg.rename(columns={col: "value"})
        seg.insert(0, "segment", col)
        seg_frames.append(seg)

    segment_report = pd.concat(seg_frames, ignore_index=True)
    segment_report = segment_report.sort_values(["error_rate", "samples"], ascending=[False, False])
    segment_report.to_csv(os.path.join(output_dir, "bad_case_segment_summary.csv"), index=False)

    metrics = {
        "oof_auc_proxy_note": "Use printed OOF AUC from train loop as canonical.",
        "sample_count": int(len(report)),
        "error_count": int((report["error_type"] != "correct").sum()),
        "error_rate_at_0_5": float((report["error_type"] != "correct").mean()),
        "false_negative_rate_at_0_5": float((report["error_type"] == "fn").mean()),
        "false_positive_rate_at_0_5": float((report["error_type"] == "fp").mean()),
    }
    with open(os.path.join(output_dir, "bad_case_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=DATA_DIR)
    parser.add_argument("--artifact-dir", default=ARTIFACT_DIR)
    parser.add_argument("--output", default="result.csv")

    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=3000)
    parser.add_argument("--depth", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--early-stopping-rounds", type=int, default=200)
    parser.add_argument("--verbose", type=int, default=200)

    parser.add_argument("--train-sample", type=int, default=None)
    parser.add_argument("--random-seed", type=int, default=42)
    return parser.parse_args()


def main(args):
    train = pd.read_csv(os.path.join(args.data_dir, "train.csv"))
    test = pd.read_csv(os.path.join(args.data_dir, "test.csv"))
    user_df = pd.read_csv(os.path.join(args.data_dir, "user_feature.csv"))
    episode_df = pd.read_csv(os.path.join(args.data_dir, "episode_feature.csv"))
    episode_additional_df = pd.read_csv(os.path.join(args.data_dir, "episode_additional.csv"))

    if args.train_sample is not None and args.train_sample < len(train):
        train = train.sample(n=args.train_sample, random_state=args.random_seed).reset_index(drop=True)

    y = train["label"]
    train_base = train.drop(columns=["label"])

    train_base["__is_train"] = 1
    test_copy = test.copy()
    test_copy["__is_train"] = 0
    full_base = pd.concat([train_base, test_copy], ignore_index=True)

    full_fe = create_features(full_base, user_df, episode_df, episode_additional_df)
    freq_cols = [
        "uid",
        "episode_id",
        "tab_name",
        "scene_name",
        "entrance_type",
        "address",
        "rg_source",
        "language",
        "uuid",
        "category_ids",
        "host",
        "producer",
        "writer",
        "category_ids_first",
        "host_first",
        "producer_first",
        "writer_first",
    ]
    freq_maps = build_frequency_maps(full_fe, freq_cols)
    full_fe = apply_frequency_maps(full_fe, freq_maps)

    train_fe = full_fe[full_fe["__is_train"] == 1].drop(columns=["__is_train"])
    test_fe = full_fe[full_fe["__is_train"] == 0].drop(columns=["__is_train"])

    cv_groups = train_fe["uid"].astype(str)

    id_cols = ["id", "uid", "episode_id"]
    feature_cols = [c for c in train_fe.columns if c not in id_cols]
    cat_cols = train_fe[feature_cols].select_dtypes(include=["object", "string"]).columns.tolist()

    for c in cat_cols:
        train_fe[c] = train_fe[c].fillna("unknown").astype(str)
        test_fe[c] = test_fe[c].fillna("unknown").astype(str)

    num_cols = train_fe[feature_cols].select_dtypes(include=[np.number]).columns.tolist()
    num_fill = {}
    for c in num_cols:
        med = float(train_fe[c].median())
        num_fill[c] = med
        train_fe[c] = train_fe[c].fillna(med)
        test_fe[c] = test_fe[c].fillna(med)

    cb_params = {
        "iterations": args.iterations,
        "depth": args.depth,
        "learning_rate": args.learning_rate,
        "random_seed": args.random_seed,
        "verbose": args.verbose,
        "l2_leaf_reg": 8,
    }

    test_pred, oof, models, stat_cols = train_model(
        train_fe,
        y,
        test_fe,
        feature_cols,
        cat_cols,
        groups=cv_groups,
        n_splits=args.n_splits,
        cb_params=cb_params,
        early_stopping_rounds=args.early_stopping_rounds,
    )

    sub = pd.DataFrame({"id": test["id"], "label": test_pred})
    sub.to_csv(args.output, index=False)
    print(f"Saved {args.output}")

    os.makedirs(args.artifact_dir, exist_ok=True)
    joblib.dump(models, os.path.join(args.artifact_dir, "catboost_models.pkl"))

    stat_maps = build_global_stat_maps(train_fe, y)
    joblib.dump(
        {
            "feature_cols": feature_cols,
            "cat_cols": cat_cols,
            "num_fill": num_fill,
            "id_cols": id_cols,
            "stat_cols": stat_cols,
            "stat_maps": stat_maps,
            "freq_maps": freq_maps,
        },
        os.path.join(args.artifact_dir, "preprocess.pkl"),
    )

    save_bad_case_artifacts(train_base, y, oof, args.artifact_dir)
    print(f"Saved artifacts to {args.artifact_dir}/")


if __name__ == "__main__":
    main(parse_args())
