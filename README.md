# AQI Lens: Hyperlocal Air Quality Predictor  

<p align="center">
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white"/>
  <img src="https://img.shields.io/badge/XGBoost-AA4A44?style=for-the-badge&logo=xgboost&logoColor=white"/>
  <img src="https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white"/>
  <a href="https://github.com/Sumithkokkula/aqi-lens/actions/workflows/tests.yml"><img src="https://github.com/Sumithkokkula/aqi-lens/actions/workflows/tests.yml/badge.svg"/></a>
</p>
Predicts street-level air quality on a **~450m grid** across Hyderabad including areas with **zero physical sensors** by fusing satellite NO₂ data with ground sensor readings using XGBoost regression.

---

## Screenshots

### City AQI Heatmap
![City AQI Heatmap — Hyderabad, ~450m grid](aqi_heatmap.png)
*Interactive heatmap showing predicted AQI across Hyderabad. Orange = Moderate (101–200), Green = Good/Satisfactory. Blue pins = the 12 CPCB sensor station locations.*

### Feature Importance & Raw Prediction Data
![Feature Importance and Raw Prediction Data](aqi_feature_importance.png)
*Feature importances in the current code (`python model.py`): NO₂ 39%, wind speed 27%, elevation 25%, road density 9%. The table shows raw per-cell predictions with all input features. (Screenshot taken before the grid-bounds fix, so its numbers differ slightly.)*

---

## The Problem

Hyderabad has ~12 government air quality sensors for a city of **10 million people**. That means most streets have no idea what their air quality actually is — yet people commute, exercise, and live in areas with potentially hazardous pollution.

---

## The Solution

AQI Lens builds a **3,600-cell geospatial grid** over the city and predicts AQI for every cell — including those far from any sensor — using a geography-aware ML model. Not simple distance interpolation, but feature-rich spatial prediction accounting for roads, terrain, and wind.

---

## How It Works

```
Sentinel-5P Satellite (NO₂ data)
        +
CPCB Ground Sensors (12 locations)
        ↓
Feature Engineering per ~450m grid cell (60 × 60):
  • NO₂ concentration  →  39% feature importance
  • Wind speed         →  27% feature importance
  • Elevation          →  25% feature importance
  • Road density       →   9% feature importance
  • Hour of day        →   0% (fixed at 10:00 for now)
        ↓
XGBoost Regression Model
(trained on sensor cells, predicts all 3,600 cells)
        ↓
Interactive Streamlit Dashboard
with Folium heatmap + sensor station panel
```

---

## Key Features

- **City-wide AQI heatmap** on a 60 × 60 grid (~450m cells) across Hyderabad
-  **Sensor station panel**: AQI at all 12 CPCB station locations (currently simulated around each station's typical level)
-  **ML-powered prediction** for sensor-absent areas using XGBoost
-  **Satellite NO₂ layer**: simulated Sentinel-5P NO₂ grid (live Google Earth Engine feed is on the roadmap)
- **CPCB AQI categories**: all six bands, from Good (0–50) to Severe (401–500)
- **Feature importance visualization**: read from the trained model
- **Raw prediction table** — inspect per-cell predictions with all input features
- ⚡ **Streamlit web app** — runs locally in one command

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| ML Model | XGBoost (Gradient Boosted Regression) |
| Web App | Streamlit |
| Map Visualization | Folium + Leaflet |
| Geospatial Grid | NumPy (60 × 60 lat/lon grid) |
| Data Processing | Pandas, NumPy |
| Satellite Data | Sentinel-5P (simulated; production uses Google Earth Engine) |

---

## 📁 Project Structure

```
aqi-lens/
├── app.py          # Streamlit web app & dashboard
├── model.py        # XGBoost training + prediction pipeline
├── features.py     # Grid generation + feature engineering
├── data.py         # CPCB sensor data + NO₂ grid simulation
├── tests/          # pytest suite (run in CI on every push)
├── requirements.txt
└── requirements-dev.txt
```

---

## 🚀 Run Locally

```bash
git clone https://github.com/Sumithkokkula/AQI-lens.git
cd AQI-lens
python3 -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

### Run the tests

```bash
pip install -r requirements-dev.txt
pytest -v
```

The 17 tests check the AQI category boundaries, that every sensor lies inside the grid, nearest-cell lookup and leave-one-out validation. GitHub Actions runs them on every push.

---

## Results

| Metric | Value (from `python model.py`) |
|---|---|
| Grid resolution | ~470m × 450m (0.25° × 0.25°, 60 × 60) |
| Total grid cells | 3,600 |
| CPCB training sensors | 12 |
| Top predictor | NO₂ satellite data (39%) |
| Highest AQI station | Nacharam: 170.3 (Moderate) |
| Lowest AQI station | KBR Park: 40.1 (Good) |
| Training MAE | 0.03 AQI (on the 12 training sensors, not a held-out score) |
| Leave-one-out MAE | 35.0 AQI (each sensor predicted by a model trained on the other 11) |
| Baseline MAE | 34.6 AQI (predict the mean of the other 11 sensors) |

**What the validation shows:** on locations it hasn't seen, the model doesn't yet beat the mean baseline (35.0 vs 34.6 AQI). The biggest misses are the two cleanest stations: KBR Park (actual 40.1, predicted 151.4) and Gandipet (actual 42.4, predicted 110.2). With 12 training points and simulated features, the model fits the training sensors almost exactly (MAE 0.03) but doesn't generalize. `python model.py` prints the full per-sensor table.

---

## Future Improvements

- [ ] Beat the mean baseline in leave-one-out validation (currently 35.0 vs 34.6 AQI)
- [ ] Integrate live Sentinel-5P data via Google Earth Engine API
- [ ] Add temporal forecasting (predict AQI 24h ahead)
- [ ] Deploy on Streamlit Cloud / Hugging Face Spaces
- [ ] Add health advisory alerts per zone

---

## 👤 Author

**Sumith Kokkula** · [LinkedIn](https://www.linkedin.com/in/sumith-kokkula-6a240b329) · [GitHub](https://github.com/Sumithkokkula)
