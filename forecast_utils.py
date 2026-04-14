import numpy as np
import pandas as pd
from datetime import timedelta
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_percentage_error, mean_squared_error, mean_absolute_error
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
import warnings

warnings.filterwarnings("ignore")


# ------------------ FEATURE ENGINEERING ------------------
def _build_features(y):
    df = pd.DataFrame({"y": y})

    for lag in [1, 2, 3, 7, 14]:
        df[f"lag_{lag}"] = df["y"].shift(lag)

    df = df.dropna()
    return df.drop(columns=["y"]), df["y"]


# ------------------ RANDOM FOREST ------------------
def _rf_forecast(y, horizon=30):
    X, y_train = _build_features(y)

    model = RandomForestRegressor(n_estimators=300, random_state=42)
    model.fit(X, y_train)

    y_ext = y.copy()
    preds = []

    for _ in range(horizon):
        Xf, _ = _build_features(y_ext)
        pred = model.predict(Xf.iloc[[-1]])[0]
        pred = max(0.0, pred)

        next_date = y_ext.index[-1] + pd.Timedelta(days=1)
        y_ext.loc[next_date] = pred
        preds.append(pred)

    dates = [(y.index[-1] + pd.Timedelta(days=i+1)).strftime("%Y-%m-%d") for i in range(horizon)]

    return dates, [round(float(p), 2) for p in preds]


# ------------------ SARIMAX ------------------
def _sarimax_forecast(y, horizon=30):
    model = SARIMAX(
        y,
        order=(1, 1, 1),
        seasonal_order=(1, 0, 1, 7),
        enforce_stationarity=False,
        enforce_invertibility=False
    )

    res = model.fit(disp=False)
    preds = res.forecast(steps=horizon)

    dates = [d.strftime("%Y-%m-%d") for d in preds.index]
    return dates, [round(float(v), 2) for v in preds.values]


# ------------------ LSTM ------------------
def _lstm_forecast(y, horizon=30):
    try:
        data = y.values.reshape(-1, 1)

        scaler = MinMaxScaler()
        data_scaled = scaler.fit_transform(data)

        window = 14

        X, Y = [], []
        for i in range(window, len(data_scaled)):
            X.append(data_scaled[i-window:i])
            Y.append(data_scaled[i])

        X, Y = np.array(X), np.array(Y)

        if len(X) < 20:
            return None

        model = Sequential()
        model.add(LSTM(64, return_sequences=True, input_shape=(window, 1)))
        model.add(LSTM(32))
        model.add(Dense(1))

        model.compile(optimizer='adam', loss='mse')

        model.fit(X, Y, epochs=15, batch_size=8, verbose=0)

        last_seq = data_scaled[-window:]
        preds = []

        for _ in range(horizon):
            pred = model.predict(last_seq.reshape(1, window, 1), verbose=0)[0][0]
            preds.append(pred)

            last_seq = np.vstack([last_seq[1:], [[pred]]])

        preds = scaler.inverse_transform(np.array(preds).reshape(-1, 1)).flatten()

        dates = [(y.index[-1] + pd.Timedelta(days=i+1)).strftime("%Y-%m-%d") for i in range(horizon)]

        return dates, [round(float(p), 2) for p in preds]

    except Exception as e:
        print("LSTM ERROR:", e)
        return None


# ------------------ FORECAST COMBINED ------------------
def forecast_both(y, horizon=30):

    rf_dates, rf_vals = _rf_forecast(y, horizon)
    sx_dates, sx_vals = _sarimax_forecast(y, horizon)

    lstm_result = _lstm_forecast(y, horizon)

    if lstm_result is None:
        lstm_dates = rf_dates
        lstm_vals = [np.nan] * len(rf_dates)
    else:
        lstm_dates, lstm_vals = lstm_result

    return {
        "rf": {"dates": rf_dates, "values": rf_vals},
        "sarimax": {"dates": sx_dates, "values": sx_vals},
        "lstm": {"dates": lstm_dates, "values": lstm_vals}
    }


# ------------------ BACKTEST ------------------
def backtest_last_k(y, k=14):

    k = min(k, len(y) // 4)
    y_train = y[:-k]
    y_test = y[-k:]

    rf_dates, rf_pred = _rf_forecast(y_train, k)
    sx_dates, sx_pred = _sarimax_forecast(y_train, k)

    lstm_result = _lstm_forecast(y_train, k)
    if lstm_result is None:
        lstm_pred = [np.nan] * k
    else:
        _, lstm_pred = lstm_result

    def calc_metrics(true, pred):
        true = np.array(true)
        pred = np.array(pred, dtype=float)

        pred = np.where(pred == None, np.nan, pred)

        mask = ~np.isnan(pred)

        if mask.sum() == 0:
            return {"MAE": None, "MAPE": None, "RMSE": None}

        mae = mean_absolute_error(true[mask], pred[mask])
        mape = mean_absolute_percentage_error(true[mask], pred[mask])
        rmse = np.sqrt(mean_squared_error(true[mask], pred[mask]))

        return {
            "MAE": float(mae),
            "MAPE": float(mape),
            "RMSE": float(rmse)
        }

    return {
        "dates": [d.strftime("%Y-%m-%d") for d in y_test.index],
        "y_true": list(map(float, y_test.values)),
        "rf_pred": rf_pred,
        "sx_pred": sx_pred,
        "lstm_pred": lstm_pred,
        "metrics": {
            "RandomForest": calc_metrics(y_test.values, rf_pred),
            "SARIMAX": calc_metrics(y_test.values, sx_pred),
            "LSTM": calc_metrics(y_test.values, lstm_pred)
        }
    }


# ------------------ DATA LOADING ------------------
def load_wide_csv(path):
    df = pd.read_csv(path)
    df = df.set_index("website")
    df.columns = pd.to_datetime(df.columns)
    return df


def get_series_for_site(df, site):
    s = df.loc[site].T
    s.index = pd.to_datetime(s.index)
    return s.astype(float)