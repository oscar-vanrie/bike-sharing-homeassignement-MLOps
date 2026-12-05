import argparse
import os

import joblib
import mlflow
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score

from features import FEATURES, add_datetime_features

parser = argparse.ArgumentParser()
parser.add_argument("--data", type=str, required=True)
args = parser.parse_args()

df = add_datetime_features(pd.read_csv(args.data))

os.makedirs("outputs", exist_ok=True)

# Getransformeerde data opslaan (zichtbaar in de job-outputs)
df[FEATURES + ["count"]].to_csv("outputs/transformed_features.csv", index=False)

model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
model.fit(df[FEATURES], df["count"])

# Metrics en parameters loggen (zichtbaar in de Metrics-tab)
mlflow.log_param("n_estimators", 100)
mlflow.log_param("rows", len(df))
mlflow.log_metric("train_r2", r2_score(df["count"], model.predict(df[FEATURES])))

joblib.dump(model, "outputs/model.joblib")
print("Klaar: model en features opgeslagen in outputs/")