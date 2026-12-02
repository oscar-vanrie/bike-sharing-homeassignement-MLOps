import argparse
import os

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from features import FEATURES, add_datetime_features

parser = argparse.ArgumentParser()
parser.add_argument("--data", type=str, required=True)
args = parser.parse_args()

df = add_datetime_features(pd.read_csv(args.data))

model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
model.fit(df[FEATURES], df["count"])

os.makedirs("outputs", exist_ok=True)
joblib.dump(model, "outputs/model.joblib")
print("Model opgeslagen in outputs/model.joblib")