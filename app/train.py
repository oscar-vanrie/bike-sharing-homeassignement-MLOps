import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from features import FEATURES, add_datetime_features

df = add_datetime_features(pd.read_csv("../data/train.csv"))

model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
model.fit(df[FEATURES], df["count"])

joblib.dump(model, "model.joblib")
print("Model opgeslagen als app/model.joblib")