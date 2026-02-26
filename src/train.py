# train.py
import numpy as np
import lightgbm as lgb
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold


def add_fold_stats(train_df, val_df, test_df):
    user_cnt = train_df.groupby("uid")["episode_id"].count()

    train_df = train_df.copy()
    val_df = val_df.copy()
    test_df = test_df.copy()

    train_df["user_play_cnt"] = train_df["uid"].map(user_cnt).fillna(0)
    val_df["user_play_cnt"] = val_df["uid"].map(user_cnt).fillna(0)
    test_df["user_play_cnt"] = test_df["uid"].map(user_cnt).fillna(0)
    return train_df, val_df, test_df


def train_model(train_df, y, test_df, feature_cols, groups):
    folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)

    oof = np.zeros(len(train_df))
    test_pred = np.zeros(len(test_df))
    models = []

    for fold, (trn_idx, val_idx) in enumerate(folds.split(train_df, y, groups=groups), 1):
        trn = train_df.iloc[trn_idx].copy()
        val = train_df.iloc[val_idx].copy()
        tst = test_df.copy()

        trn, val, tst = add_fold_stats(trn, val, tst)

        X_trn = trn[feature_cols + ["user_play_cnt"]]
        y_trn = y.iloc[trn_idx]
        X_val = val[feature_cols + ["user_play_cnt"]]
        y_val = y.iloc[val_idx]
        X_tst = tst[feature_cols + ["user_play_cnt"]]

        object_cols = X_trn.select_dtypes(include=["object", "string"]).columns.tolist()
        if object_cols:
            raise ValueError(f"Non-numeric features found: {object_cols}")

        model = lgb.LGBMClassifier(
            objective="binary",
            learning_rate=0.05,
            n_estimators=5000,
            num_leaves=64,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
        )

        model.fit(
            X_trn,
            y_trn,
            eval_set=[(X_val, y_val)],
            eval_metric="auc",
            callbacks=[lgb.early_stopping(200), lgb.log_evaluation(200)],
        )

        oof[val_idx] = model.predict_proba(X_val)[:, 1]
        test_pred += model.predict_proba(X_tst)[:, 1] / folds.n_splits
        models.append(model)

        print(f"Fold {fold} AUC: {roc_auc_score(y_val, oof[val_idx]):.6f}")

    print(f"OOF AUC: {roc_auc_score(y, oof):.6f}")
    return test_pred, oof, models
