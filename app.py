import os
from flask import Flask, render_template, request, jsonify, session, redirect, url_for, send_file
import pandas as pd

from forecast_utils import load_wide_csv, get_series_for_site, forecast_both, backtest_last_k

app = Flask(__name__)
app.secret_key = "secret"

DATA_PATH = "data/web_traffic_sites_wideformat.csv"

def get_data():
    return load_wide_csv(DATA_PATH)

def login_required(f):
    from functools import wraps
    @wraps(f)
    def wrapper(*args, **kwargs):
        if "user" not in session:
            return redirect("/login")
        return f(*args, **kwargs)
    return wrapper

@app.route("/login", methods=["GET","POST"])
def login():
    if request.method == "POST":
        if request.form["username"] == "admin" and request.form["password"] == "admin123":
            session["user"] = "admin"
            return redirect("/")
    return render_template("login.html")

@app.route("/logout")
def logout():
    session.clear()
    return redirect("/login")

@app.route("/")
@login_required
def home():
    return render_template("index.html")

@app.route("/api/sites")
def sites():
    df = get_data()
    return jsonify([{"id": s, "text": s} for s in df.index])

@app.route("/api/forecast")
def forecast():
    site = request.args.get("site")
    df = get_data()
    y = get_series_for_site(df, site)

    return jsonify({
        "history": {
            "dates": [d.strftime("%Y-%m-%d") for d in y.index],
            "values": list(map(float, y.values))
        },
        "forecast": forecast_both(y),
        "backtest": backtest_last_k(y)
    })


# ✅ FINAL CSV EXPORT (FIXED)
@app.route("/api/export_csv")
@login_required
def export_csv():
    site = request.args.get("site")

    df = get_data()
    y = get_series_for_site(df, site)

    forecast = forecast_both(y)

    # DEBUG (optional)
    print("FORECAST DATA:", forecast)

    # ✅ Always generate dates (avoid duplicate issue)
    last_date = y.index[-1]
    dates = pd.date_range(start=last_date, periods=30, freq='D')
    date_col = dates.strftime("%Y-%m-%d")

    # ✅ Extract values safely
    def extract_values(model):
        if isinstance(model, dict):
            return model.get("values", [])
        elif isinstance(model, list):
            return model
        return []

    rf = extract_values(forecast.get("rf"))

    # 🔥 FIX SARIMAX (handles ALL cases)
    sarimax = extract_values(
        forecast.get("sarimax") or
        forecast.get("sarimax_forecast") or
        forecast.get("arima") or
        forecast.get("arima_forecast")
    )

    lstm = extract_values(forecast.get("lstm"))

    # ✅ Ensure length = 30
    def fix_length(arr):
        if len(arr) >= 30:
            return arr[:30]
        return arr + [None] * (30 - len(arr))

    rf = fix_length(rf)
    sarimax = fix_length(sarimax)
    lstm = fix_length(lstm)

    # ✅ Create DataFrame (NO duplicate date)
    df_export = pd.DataFrame({
        "Date": date_col,
        "RF": rf,
        "SARIMAX": sarimax,
        "LSTM": lstm
    })

    file_path = f"{site if site else 'forecast'}_forecast.csv"
    df_export.to_csv(file_path, index=False)

    return send_file(file_path, as_attachment=True)


if __name__ == "__main__":
    app.run(debug=True)