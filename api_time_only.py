from flask import Flask, request, jsonify
import joblib, json, pandas as pd, numpy as np
from datetime import datetime, timedelta

MODEL_PATH = "./parking_timeonly_model.pkl"
META_PATH = "./parking_timeonly_meta.json"

app = Flask(__name__)
@app.get("/")
def health():
    return {"ok": True}
pipe = joblib.load(MODEL_PATH)
with open(META_PATH, "r") as f:
    META = json.load(f)

def parse_time_to_minute_of_day(tstr: str) -> int:
    """
    Accept 'HH:MM' or 'HH:MM:SS'
    Return minute-of-day in [0, 1439]
    """
    fmt = "%H:%M:%S" if tstr.count(":") == 2 else "%H:%M"
    dt = datetime.strptime(tstr, fmt)
    return dt.hour * 60 + dt.minute

def features_from_arrival(zone_number: int, minute_of_day: int):
    rad = 2 * np.pi * (minute_of_day % 1440) / 1440.0
    row = {"sin_time": np.sin(rad), "cos_time": np.cos(rad), "zone_number": int(zone_number)}
    return pd.DataFrame([row])

@app.route("/predict", methods=["POST"])
def predict():
    """
    JSON:
    {
      "zone_number": 7988,
      "commute_minutes": 12,
      "now_time": "09:30"   // or "09:30:00"
    }
    """
    data = request.get_json(force=True)
    try:
        zone = int(data["zone_number"])
        commute = float(data.get("commute_minutes", 0))
        now_time = data["now_time"]  # HH:MM or HH:MM:SS
    except Exception:
        return jsonify({"error": "Required keys: zone_number, now_time; optional: commute_minutes"}), 400

    mod = 1440
    now_mod = parse_time_to_minute_of_day(now_time)
    arr_mod = int((now_mod + round(commute)) % mod)

    X = features_from_arrival(zone, arr_mod)
    prob_unocc = float(pipe.predict_proba(X)[:,1][0])

    return jsonify({
        "zone_number": zone,
        "now_time": now_time,
        "arrival_minute_of_day": arr_mod,
        "prob_unoccupied": prob_unocc,
    })

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000)
