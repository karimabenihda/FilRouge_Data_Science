import pandas as pd
import numpy as np
import mlflow
import mlflow.keras
import matplotlib.pyplot as plt
import tempfile
import os

from sklearn.preprocessing import LabelEncoder, OneHotEncoder, MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout

# ─── Config ───────────────────────────────────────────────
WINDOW       = 12
EPOCHS       = 150
LSTM1_UNITS  = 64
LSTM2_UNITS  = 32
DROPOUT      = 0.2
OPTIMIZER    = "adam"
LOSS         = "mse"
TRAIN_SPLIT  = 0.7

mlflow.set_tracking_uri("http://127.0.0.1:5000") 
mlflow.set_experiment("LSTM Sales")

with mlflow.start_run(run_name="LSTM_Morocco_Sales"):

    # ── 1. Load data ───────────────────────────────────────
    df = pd.read_csv('data/lstm_sales_morocco.csv', parse_dates=['Order Date'])

    # ── 2. Encoding ────────────────────────────────────────
    ohe_categories = ['brand', 'season', 'Segment', 'Ship Mode']
    le_categories  = ['Sub-Category', 'City', 'Region', 'Category']

    le = LabelEncoder()
    for c in le_categories:
        df[c] = le.fit_transform(df[c])

    ohe = OneHotEncoder(sparse_output=False)
    encoded    = ohe.fit_transform(df[ohe_categories])
    encoded_df = pd.DataFrame(encoded, columns=ohe.get_feature_names_out(ohe_categories))
    df = df.drop(columns=ohe_categories)
    df = pd.concat([df, encoded_df], axis=1)

    # ── 3. Scale numeric features ──────────────────────────
    scaler    = MinMaxScaler()
    numerical = ['Quantity', 'Discount', 'Profit']
    df[numerical] = scaler.fit_transform(df[numerical])

    # ── 4. Monthly sales time series ──────────────────────
    df.set_index('Order Date', inplace=True)
    monthly_sales = df['Sales'].resample('ME').sum()

    sales_scaled        = MinMaxScaler()
    monthly_sales_scaled = sales_scaled.fit_transform(monthly_sales.values.reshape(-1, 1))

    # ── 5. Create sequences ────────────────────────────────
    def create_sequence(data, window=12):
        X, y = [], []
        for i in range(len(data) - window):
            X.append(data[i:i + window])
            y.append(data[i + window])
        return np.array(X), np.array(y)

    X, y = create_sequence(monthly_sales_scaled, window=WINDOW)

    split   = int(len(X) * TRAIN_SPLIT)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    X_train = X_train.reshape((X_train.shape[0], X_train.shape[1], 1))
    X_test  = X_test.reshape((X_test.shape[0],  X_test.shape[1],  1))

    # ── 6. Log hyperparameters ─────────────────────────────
    mlflow.log_params({
        "window":       WINDOW,
        "epochs":       EPOCHS,
        "lstm1_units":  LSTM1_UNITS,
        "lstm2_units":  LSTM2_UNITS,
        "dropout":      DROPOUT,
        "optimizer":    OPTIMIZER,
        "loss":         LOSS,
        "train_split":  TRAIN_SPLIT,
        "train_samples": len(X_train),
        "test_samples":  len(X_test),
        "total_months":  len(monthly_sales),
    })

    # ── 7. Build model ─────────────────────────────────────
    model = Sequential([
        LSTM(LSTM1_UNITS, return_sequences=True, input_shape=(WINDOW, 1)),
        Dropout(DROPOUT),
        LSTM(LSTM2_UNITS),
        Dropout(DROPOUT),
        Dense(1)
    ])
    model.compile(optimizer=OPTIMIZER, loss=LOSS)

    # ── 8. Train & log epoch metrics ──────────────────────
    history = model.fit(
        X_train, y_train,
        epochs=EPOCHS,
        validation_data=(X_test, y_test),
        verbose=1
    )

    for epoch, (loss, val_loss) in enumerate(
        zip(history.history['loss'], history.history['val_loss'])
    ):
        mlflow.log_metric("train_loss", loss,     step=epoch)
        mlflow.log_metric("val_loss",   val_loss, step=epoch)

    # ── 9. Evaluate & log metrics ──────────────────────────
    y_pred       = model.predict(X_test)
    y_pred_real  = sales_scaled.inverse_transform(y_pred)
    y_test_real  = sales_scaled.inverse_transform(y_test)

    mse  = mean_squared_error(y_test_real, y_pred_real)
    mae  = mean_absolute_error(y_test_real, y_pred_real)
    rmse = np.sqrt(mse)
    r2   = r2_score(y_test_real, y_pred_real)

    mlflow.log_metrics({
        "MSE":      mse,
        "MAE":      mae,
        "RMSE":     rmse,
        "R2_Score": r2,
    })

    print(f"MSE: {mse:.4f} | RMSE: {rmse:.4f} | MAE: {mae:.4f} | R2: {r2:.4f}")

    # ── 10. Log prediction plot as artifact ────────────────
    with tempfile.TemporaryDirectory() as tmp:
        plot_path = os.path.join(tmp, "predictions.png")
        plt.figure(figsize=(10, 5))
        plt.plot(y_test_real,  label="Real Sales",      color="#1e3753")
        plt.plot(y_pred_real,  label="Predicted Sales", color="#c8ad93", linestyle="--")
        plt.title("LSTM Sales Forecast — Real vs Predicted")
        plt.xlabel("Time Steps")
        plt.ylabel("Sales")
        plt.legend()
        plt.tight_layout()
        plt.savefig(plot_path)
        plt.close()
        mlflow.log_artifact(plot_path)

        # ── 11. Log loss curve ─────────────────────────────
        loss_path = os.path.join(tmp, "loss_curve.png")
        plt.figure(figsize=(8, 4))
        plt.plot(history.history['loss'],     label="Train Loss", color="#1e3753")
        plt.plot(history.history['val_loss'], label="Val Loss",   color="#c8ad93")
        plt.title("Training vs Validation Loss")
        plt.xlabel("Epoch")
        plt.ylabel("MSE Loss")
        plt.legend()
        plt.tight_layout()
        plt.savefig(loss_path)
        plt.close()
        mlflow.log_artifact(loss_path)

    # ── 12. Save & log model ───────────────────────────────
    model.save("sales_predictor.keras")
    mlflow.keras.log_model(model, name="lstm_sales_model")
    mlflow.set_tag("model_type", "LSTM — 2 layers with Dropout")
    mlflow.set_tag("dataset",    "lstm_sales_morocco.csv")
    mlflow.set_tag("target",     "Monthly Sales Forecast")

    print("MLflow run complete. Open UI: mlflow server --port 5000")