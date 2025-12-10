from flask import Flask, render_template, request
import tensorflow as tf
import numpy as np
import os
from tensorflow.keras.preprocessing import image

# -----------------------------
# ⚙️ Flask App Configuration
# -----------------------------
app = Flask(__name__)

MODEL_PATH = "tomato_model.h5"
UPLOAD_FOLDER = "static/uploads"

# Create upload folder if not exists
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# -----------------------------
# 📦 Load Trained Model
# -----------------------------
print("📦 Loading model...")
model = tf.keras.models.load_model(MODEL_PATH)
print("✅ Model loaded successfully!")

# -----------------------------
# 🍅 CLASS NAMES (Fixed — No Dataset Needed)
# -----------------------------
class_names = [
    "Tomato___Bacterial_spot",
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___Leaf_Mold",
    "Tomato___Septoria_leaf_spot",
    "Tomato___Spider_mites",
    "Tomato___Target_Spot",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato___Tomato_mosaic_virus",
    "Tomato___healthy"
]

print("📂 Classes:", class_names)

# -----------------------------
# 🌿 Flask Route for Prediction
# -----------------------------
@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    confidence = None
    img_path = None

    if request.method == "POST":
        file = request.files["file"]
        if file:
            img_path = os.path.join(UPLOAD_FOLDER, file.filename)
            file.save(img_path)

            # Preprocess image
            img = image.load_img(img_path, target_size=(224, 224))
            img_array = image.img_to_array(img)
            img_array = np.expand_dims(img_array, axis=0) / 255.0

            # Make prediction
            pred = model.predict(img_array)[0]
            pred_idx = np.argmax(pred)
            prediction = class_names[pred_idx]
            confidence = round(pred[pred_idx] * 100, 2)

    return render_template(
        "index.html",
        prediction=prediction,
        confidence=confidence,
        img_path=img_path
    )

# -----------------------------
# 🚀 Run Flask App
# -----------------------------
if __name__ == "__main__":
    app.run(debug=True)
