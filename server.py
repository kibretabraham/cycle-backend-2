from flask import Flask, request, jsonify, send_file
import pandas as pd
import numpy as np
import os
import tensorflow as tf

app = Flask(__name__)


CSV_FILE = "cycles_cloud.csv"
MODEL_FILE = "model.tflite"

# -----------------------------------
# ✅ TRAIN MODEL FUNCTION
# -----------------------------------
def train_model():
    if not os.path.exists(CSV_FILE):
        print("❌ No data yet. Skipping training.")
        return False

    df = pd.read_csv(CSV_FILE)

    if len(df) < 5:
        print("❌ Not enough data to train.")
        return False

    # Features
    X = df[["last_cycle", "mood", "symptoms", "stress"]].values.astype(np.float32)

    # Target (adjustment)
    y = df["adjustment"].values.astype(np.float32)

    # Build model
    model = tf.keras.Sequential([
        tf.keras.layers.Dense(16, activation="relu", input_shape=(4,)),
        tf.keras.layers.Dense(8, activation="relu"),
        tf.keras.layers.Dense(1)
    ])

    model.compile(optimizer="adam", loss="mse")

    model.fit(X, y, epochs=50, verbose=0)

    # Convert to TFLite
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    tflite_model = converter.convert()

    with open(MODEL_FILE, "wb") as f:
        f.write(tflite_model)

    print("✅ Model trained and saved as model.tflite")
    return True


# -----------------------------------
# ✅ UPLOAD ENDPOINT
# -----------------------------------
@app.route("/upload_cycle", methods=["POST"])
def upload_cycle():
    try:
        data = request.json

        new_row = {
            "user_id": data["user_id"],
            "last_cycle": data["last_cycle"],
            "mood": data["mood"],
            "symptoms": data["symptoms"],
            "stress": data["stress"],
            "adjustment": 0  # you can improve this later
        }

        # Save to CSV
        if not os.path.exists(CSV_FILE):
            df = pd.DataFrame([new_row])
        else:
            df = pd.read_csv(CSV_FILE)
            df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)

        df.to_csv(CSV_FILE, index=False)

        print("✅ Data saved")

        # 🔥 AUTO TRAIN MODEL
        trained = train_model()

        return jsonify({
            "status": "success",
            "trained": trained
        })

    except Exception as e:
        print("❌ ERROR:", str(e))
        return jsonify({"status": "error", "message": str(e)}), 500


# -----------------------------------
# ✅ DOWNLOAD MODEL ENDPOINT
# -----------------------------------
@app.route("/download_model", methods=["GET"])
def download_model():
    try:
        if not os.path.exists(MODEL_FILE):
            return jsonify({"error": "Model not found"}), 404

        return send_file(
            MODEL_FILE,
            mimetype="application/octet-stream",
            as_attachment=True
        )

    except Exception as e:
        print("❌ ERROR:", str(e))
        return jsonify({"status": "error", "message": str(e)}), 500


# -----------------------------------
# ✅ TEST ENDPOINT (IMPORTANT)
# -----------------------------------
@app.route("/", methods=["GET"])
def home():
    return "✅ Server is running"



# -----------------------------------
# ✅ RUN SERVER
# -----------------------------------
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)