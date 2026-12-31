import pandas as pd
import pytest

from data import (
    GRID_SIZE,
    HYD_LAT_MAX,
    HYD_LAT_MIN,
    HYD_LON_MAX,
    HYD_LON_MIN,
    aqi_category,
    get_sensor_readings,
)
from features import build_feature_grid
from model import FEATURES, check_sensors_inside_grid, find_nearest_cell, leave_one_out


@pytest.mark.parametrize(
    "aqi, expected",
    [
        (0, "Good"), (50, "Good"),
        (51, "Satisfactory"), (100, "Satisfactory"),
        (101, "Moderate"), (200, "Moderate"),
        (201, "Poor"), (300, "Poor"),
        (301, "Very Poor"), (400, "Very Poor"),
        (401, "Severe"), (500, "Severe"),
    ],
)
def test_aqi_category_matches_cpcb_bands(aqi, expected):
    assert aqi_category(aqi) == expected


@pytest.fixture(scope="module")
def grid():
    return build_feature_grid()


def test_feature_grid_shape_and_bounds(grid):
    assert len(grid) == GRID_SIZE * GRID_SIZE
    assert not grid[FEATURES].isna().any().any()
    assert grid["lat"].between(HYD_LAT_MIN, HYD_LAT_MAX).all()
    assert grid["lon"].between(HYD_LON_MIN, HYD_LON_MAX).all()


def test_all_real_sensors_are_inside_grid():
    check_sensors_inside_grid(get_sensor_readings())  # must not raise


def test_sensor_outside_grid_is_rejected():
    outside = pd.DataFrame(
        [{"name": "Far Away", "lat": HYD_LAT_MAX + 0.1, "lon": HYD_LON_MIN}]
    )
    with pytest.raises(ValueError, match="Far Away"):
        check_sensors_inside_grid(outside)


def test_find_nearest_cell_returns_the_cell_itself(grid):
    row = grid.iloc[1234]
    assert find_nearest_cell(grid, row["lat"], row["lon"]) == grid.index[1234]


def test_leave_one_out_covers_every_sensor(grid):
    sensors = get_sensor_readings()
    rows = []
    for _, s in sensors.iterrows():
        r = grid.loc[find_nearest_cell(grid, s["lat"], s["lon"])].copy()
        r["aqi"], r["sensor_name"] = s["aqi"], s["name"]
        rows.append(r)
    model_mae, base_mae, res = leave_one_out(pd.DataFrame(rows))
    assert sorted(res["sensor"]) == sorted(sensors["name"])
    assert model_mae > 0 and base_mae > 0
