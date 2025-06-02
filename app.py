
from flask import Flask, render_template, request,jsonify
import pickle
import numpy as np

app = Flask(__name__)

# Load scaler and models
scaler = pickle.load(open("scaler.pkl", "rb"))
rf_pm25 = pickle.load(open("rf_pm25.pkl", "rb"))
gbr_pm25 = pickle.load(open("gbr_pm25.pkl", "rb"))
rf_pm10 = pickle.load(open("rf_pm10.pkl", "rb"))
gbr_pm10 = pickle.load(open("gbr_pm10.pkl", "rb"))

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    if request.method == "POST":
        aod = float(request.form["aod"])
        lst = float(request.form["lst"])
        ndvi = float(request.form["ndvi"])
        soil_moisture = float(request.form["soil_moisture"])
        
        # Scale input
        features = scaler.transform([[aod, lst, ndvi, 0, soil_moisture]])  # Assuming precip = 0
        
        # Predict PM2.5
        pred_pm25_rf = rf_pm25.predict(features)[0]
        pred_pm25_gbr = gbr_pm25.predict(features)[0]
        avg_pm25 = round((pred_pm25_rf + pred_pm25_gbr) / 2, 2)

        # Predict PM10
        pred_pm10_rf = rf_pm10.predict(features)[0]
        pred_pm10_gbr = gbr_pm10.predict(features)[0]
        avg_pm10 = round((pred_pm10_rf + pred_pm10_gbr) / 2, 2)

        prediction = {
            "pm25": {
                "rf": round(pred_pm25_rf, 2),
                "gbr": round(pred_pm25_gbr, 2),
                "avg": avg_pm25
            },
            "pm10": {
                "rf": round(pred_pm10_rf, 2),
                "gbr": round(pred_pm10_gbr, 2),
                "avg": avg_pm10
            }
        }

    return render_template("index.html", prediction=prediction)

if __name__ == "__main__":
    app.run(debug=True)
