import os
import joblib
import numpy as np
import pandas as pd

from feature_engineering import create_features, fit_label_encoders, transform_label_encoders
from train import train_model


DATA_DIR = "data"
ARTIFACT_DIR = "artifacts"


train = pd.read_csv(os.path.join(DATA_DIR, "train.csv"))
test = pd.read_csv(os.path.join(DATA_DIR, "test.csv"))
user_df = pd.read_csv(os.path.join(DATA_DIR, "user_feature.csv"))
episode_df = pd.read_csv(os.path.join(DATA_DIR, "episode_feature.csv"))

y = train["label"]
train_base = train.drop(columns=["label"])

train_fe = create_features(train_base, user_df, episode_df)
test_fe = create_features(test, user_df, episode_df)

# use uid for grouped CV to avoid user leakage
cv_groups = train_fe["uid"].astype(str)

ID_COLS = ["id", "uid", "episode_id"]

# encode every non-id object/string feature
cat_cols = train_fe.select_dtypes(include=["object", "string"]).columns.tolist()
cat_cols = [c for c in cat_cols if c not in ID_COLS]

encoders = fit_label_encoders(train_fe, cat_cols)
train_fe = transform_label_encoders(train_fe, encoders)
test_fe = transform_label_encoders(test_fe, encoders)

# fill numeric missing values with train median
num_cols = train_fe.select_dtypes(include=[np.number]).columns.tolist()
num_cols = [c for c in num_cols if c not in ID_COLS]
num_fill = {}
for c in num_cols:
    med = train_fe[c].median()
    num_fill[c] = med
    train_fe[c] = train_fe[c].fillna(med)
    test_fe[c] = test_fe[c].fillna(med)

feature_cols = [c for c in train_fe.columns if c not in ID_COLS]

bad_cols = train_fe[feature_cols].select_dtypes(include=["object", "string"]).columns.tolist()
if bad_cols:
    raise ValueError(f"These feature columns are still non-numeric: {bad_cols}")

test_pred, oof, models = train_model(train_fe, y, test_fe, feature_cols, groups=cv_groups)

sub = pd.DataFrame({"id": test["id"], "label": test_pred})
sub.to_csv("result.csv", index=False)
print("Saved result.csv")

os.makedirs(ARTIFACT_DIR, exist_ok=True)
joblib.dump(models, os.path.join(ARTIFACT_DIR, "lgbm_models.pkl"))
joblib.dump(
    {
        "feature_cols": feature_cols,
        "cat_cols": cat_cols,
        "encoders": encoders,
        "num_fill": num_fill,
        "id_cols": ID_COLS,
    },
    os.path.join(ARTIFACT_DIR, "preprocess.pkl"),
)
print("Saved artifacts to artifacts/")
