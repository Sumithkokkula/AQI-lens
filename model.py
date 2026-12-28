import numpy as np
import pandas as pd
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error
from data import get_sensor_readings, HYD_LAT_MIN, HYD_LAT_MAX, HYD_LON_MIN, HYD_LON_MAX
from features import build_feature_grid

FEATURES = ["no2", "road_density", "elevation", "wind_speed", "hour_of_day"]

def find_nearest_cell(grid_df, lat, lon):
    dist = np.sqrt((grid_df["lat"] - lat)**2 + (grid_df["lon"] - lon)**2)
    return dist.idxmin()

def check_sensors_inside_grid(sensors):
    """Fail loudly if a sensor lies outside the grid.

    find_nearest_cell would otherwise snap it to an edge cell, so the model
    would train on features from a different place than the sensor.
    """
    outside = sensors[
        ~sensors["lat"].between(HYD_LAT_MIN, HYD_LAT_MAX)
        | ~sensors["lon"].between(HYD_LON_MIN, HYD_LON_MAX)
    ]
    if len(outside):
        raise ValueError(
            f"Sensors outside the grid bounds: {', '.join(outside['name'])}. "
            "Widen HYD_LAT_*/HYD_LON_* in data.py."
        )

def make_model():
    return XGBRegressor(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        verbosity=0,
    )

def leave_one_out(train_df):
    """Hold out each sensor in turn, train on the other 11, predict the one left out.

    Training MAE on 12 points mostly measures memorization. This answers the
    question the project cares about: how well does the model predict AQI at
    a place it has no sensor for? The baseline predicts the mean AQI of the
    other 11 sensors, so the model has to beat a guess that ignores features.
    """
    rows = []
    for i in train_df.index:
        train, test = train_df.drop(index=i), train_df.loc[[i]]
        model = make_model()
        model.fit(train[FEATURES], train["aqi"])
        pred = float(model.predict(test[FEATURES])[0])
        rows.append({
            "sensor":   test["sensor_name"].iloc[0],
            "actual":   float(test["aqi"].iloc[0]),
            "model":    pred,
            "baseline": float(train["aqi"].mean()),
        })
    res = pd.DataFrame(rows)
    model_mae = mean_absolute_error(res["actual"], res["model"])
    base_mae = mean_absolute_error(res["actual"], res["baseline"])
    print("\nLeave-one-out validation (each sensor predicted by a model that never saw it):")
    print(res.round(1).to_string(index=False))
    print(f"Leave-one-out MAE: {model_mae:.1f} AQI | mean-of-other-sensors baseline: {base_mae:.1f} AQI\n")
    return model_mae, base_mae, res

def train_and_predict():
    print("Building feature grid...")
    grid_df = build_feature_grid()

    print("Loading sensor readings...")
    sensors = get_sensor_readings()
    check_sensors_inside_grid(sensors)

    train_rows = []
    for _, sensor in sensors.iterrows():
        idx = find_nearest_cell(grid_df, sensor["lat"], sensor["lon"])
        row = grid_df.loc[idx].copy()
        row["aqi"] = sensor["aqi"]
        row["sensor_name"] = sensor["name"]
        train_rows.append(row)
    train_df = pd.DataFrame(train_rows)

    X_train = train_df[FEATURES]
    y_train = train_df["aqi"]

    leave_one_out(train_df)

    print(f"Training XGBoost on {len(X_train)} sensor locations...")
    model = make_model()
    model.fit(X_train, y_train)

    train_preds = model.predict(X_train)
    mae = mean_absolute_error(y_train, train_preds)
    print(f"Training MAE: {mae:.2f} AQI units")

    print("Predicting AQI for all grid cells...")
    X_all = grid_df[FEATURES]
    grid_df["predicted_aqi"] = model.predict(X_all)
    grid_df["predicted_aqi"] = grid_df["predicted_aqi"].clip(0, 500).round(1)

    importance = dict(zip(FEATURES, model.feature_importances_))
    print("\nFeature importances:")
    for f, imp in sorted(importance.items(), key=lambda x: -x[1]):
        print(f"  {f}: {imp:.3f}")

    grid_df.to_csv("predictions.csv", index=False)
    print(f"\nSaved predictions.csv ({len(grid_df)} cells)")
    return grid_df, sensors, model

if __name__ == "__main__":
    train_and_predict()