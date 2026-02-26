import numpy as np
from catboost import CatBoostClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold


def _add_group_stats(trn, val, tst, group_col, y_trn, prefix):
    tmp = trn[[group_col]].copy()
    tmp["label"] = y_trn.values
    stats = tmp.groupby(group_col)["label"].agg(["mean", "count"])
    rate_map = stats["mean"]
    cnt_map = stats["count"]

    global_mean = float(y_trn.mean())
    for df in (trn, val, tst):
        df[f"{prefix}_label_rate"] = df[group_col].map(rate_map).fillna(global_mean)
        df[f"{prefix}_cnt"] = df[group_col].map(cnt_map).fillna(0)


def add_fold_stats(train_df, val_df, test_df, y_trn):
    user_cnt = train_df.groupby("uid")["episode_id"].count()
    episode_cnt = train_df.groupby("episode_id")["uid"].count()

    train_df = train_df.copy()
    val_df = val_df.copy()
    test_df = test_df.copy()

    train_df["user_play_cnt"] = train_df["uid"].map(user_cnt).fillna(0)
    val_df["user_play_cnt"] = val_df["uid"].map(user_cnt).fillna(0)
    test_df["user_play_cnt"] = test_df["uid"].map(user_cnt).fillna(0)

    train_df["episode_play_cnt"] = train_df["episode_id"].map(episode_cnt).fillna(0)
    val_df["episode_play_cnt"] = val_df["episode_id"].map(episode_cnt).fillna(0)
    test_df["episode_play_cnt"] = test_df["episode_id"].map(episode_cnt).fillna(0)

    _add_group_stats(train_df, val_df, test_df, "tab_name", y_trn, "tab")
    _add_group_stats(train_df, val_df, test_df, "scene_name", y_trn, "scene")
    _add_group_stats(train_df, val_df, test_df, "entrance_type", y_trn, "entrance")

    combo_col = "tab_scene_combo"
    train_df[combo_col] = train_df["tab_name"].astype(str) + "_" + train_df["scene_name"].astype(str)
    val_df[combo_col] = val_df["tab_name"].astype(str) + "_" + val_df["scene_name"].astype(str)
    test_df[combo_col] = test_df["tab_name"].astype(str) + "_" + test_df["scene_name"].astype(str)
    _add_group_stats(train_df, val_df, test_df, combo_col, y_trn, "tab_scene")

    train_df = train_df.drop(columns=[combo_col])
    val_df = val_df.drop(columns=[combo_col])
    test_df = test_df.drop(columns=[combo_col])

    return train_df, val_df, test_df


def train_model(
    train_df,
    y,
    test_df,
    feature_cols,
    cat_cols,
    groups,
    n_splits=5,
    cb_params=None,
    early_stopping_rounds=200,
):
    folds = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=42)

    oof = np.zeros(len(train_df))
    test_pred = np.zeros(len(test_df))
    models = []

    stat_cols = [
        "user_play_cnt",
        "episode_play_cnt",
        "tab_label_rate",
        "tab_cnt",
        "scene_label_rate",
        "scene_cnt",
        "entrance_label_rate",
        "entrance_cnt",
        "tab_scene_label_rate",
        "tab_scene_cnt",
    ]

    default_cb_params = {
        "loss_function": "Logloss",
        "eval_metric": "AUC",
        "learning_rate": 0.05,
        "depth": 8,
        "iterations": 3000,
        "random_seed": 42,
        "allow_writing_files": False,
        "verbose": 200,
    }
    if cb_params:
        default_cb_params.update(cb_params)

    for fold, (trn_idx, val_idx) in enumerate(folds.split(train_df, y, groups=groups), 1):
        trn = train_df.iloc[trn_idx].copy()
        val = train_df.iloc[val_idx].copy()
        tst = test_df.copy()
        y_trn = y.iloc[trn_idx]
        y_val = y.iloc[val_idx]

        trn, val, tst = add_fold_stats(trn, val, tst, y_trn=y_trn)

        fold_feature_cols = feature_cols + stat_cols
        X_trn = trn[fold_feature_cols]
        X_val = val[fold_feature_cols]
        X_tst = tst[fold_feature_cols]

        cat_feature_cols = [c for c in cat_cols if c in fold_feature_cols]
        cat_feature_indices = [fold_feature_cols.index(c) for c in cat_feature_cols]

        cb_model = CatBoostClassifier(**default_cb_params)
        cb_model.fit(
            X_trn,
            y_trn,
            eval_set=(X_val, y_val),
            cat_features=cat_feature_indices,
            use_best_model=True,
            early_stopping_rounds=early_stopping_rounds,
        )

        val_pred = cb_model.predict_proba(X_val)[:, 1]
        oof[val_idx] = val_pred

        test_pred += cb_model.predict_proba(X_tst)[:, 1] / folds.n_splits

        models.append(cb_model)
        fold_auc = roc_auc_score(y_val, val_pred)
        print(f"Fold {fold} AUC: {fold_auc:.6f}")

    final_auc = roc_auc_score(y, oof)
    print(f"OOF AUC: {final_auc:.6f}")
    return test_pred, oof, models, stat_cols
