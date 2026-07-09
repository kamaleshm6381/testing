import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2' # Suppress TF info/warnings

import warnings
warnings.filterwarnings("ignore") # Suppress keras UserWarnings

from flask import Flask, render_template, request
import tensorflow as tf
from tensorflow.keras.models import load_model  # type: ignore
from tensorflow.keras.preprocessing import image  # type: ignore
from tensorflow.keras.metrics import AUC  # type: ignore
import numpy as np

app = Flask(__name__)

# If your custom metrics / layers are used in model, map them here
dependencies = {
    'auc_roc': AUC
}

# Map class index -> verbose name
verbose_name = {
    0: 'Actinic keratoses and intraepithelial carcinomae',
    1: 'Basal cell carcinoma',
    2: 'Benign keratosis-like lesions',
    3: 'Dermatofibroma',
    4: 'Melanocytic nevi',
    5: 'Pyogenic granulomas and hemorrhage',
    6: 'Melanoma',
}

# Treatment recommendations (general, non-prescriptive)
# IMPORTANT: These are general informational suggestions only — NOT a diagnosis or medical advice.
treatment_recommendations = {
    0: (
        "Actinic keratoses / intraepithelial carcinomae:\n"
        "- Often treated by cryotherapy (liquid nitrogen), topical agents (5-fluorouracil, imiquimod), "
        "photodynamic therapy, or curettage depending on size/location.\n"
        "- Regular dermatologic follow-up is important because lesions can progress to invasive cancer."
    ),
    1: (
        "Basal cell carcinoma:\n"
        "- Usually managed by surgical excision (Mohs surgery for high-risk areas), curettage and electrodessication, "
        "or topical/photodynamic therapies for superficial types.\n"
        "- Early dermatology referral is recommended."
    ),
    2: (
        "Benign keratosis-like lesions (e.g., seborrheic keratosis):\n"
        "- Typically benign; removal is optional for cosmetic or symptomatic reasons (cryotherapy, shave/excision).\n"
        "- Confirm with dermatology if appearance is unusual or changing."
    ),
    3: (
        "Dermatofibroma:\n"
        "- Benign skin nodule; usually requires no treatment unless symptomatic or for cosmetic reasons (excision).\n"
        "- Consult dermatologist if it changes or grows rapidly."
    ),
    4: (
        "Melanocytic nevi (moles):\n"
        "- Most are benign; changes in size, color, shape, bleeding require urgent dermatologic evaluation.\n"
        "- Suspicious lesions may be excised and biopsied to rule out melanoma."
    ),
    5: (
        "Pyogenic granuloma / hemorrhagic lesion:\n"
        "- Often treated by excision, curettage and cautery, or laser depending on size/location.\n"
        "- Keep area clean; seek dermatology for diagnosis and removal options."
    ),
    6: (
        "Melanoma:\n"
        "- Potentially serious — urgent evaluation by a dermatologist is required.\n"
        "- Typical management includes surgical excision with appropriate margins and staging; further treatment depends on depth and stage.\n"
        "- Do NOT delay seeing a specialist."
    ),
}

# Load your model (update path as needed)
MODEL_PATH = os.path.join(app.root_path, "model", "skin.h5")
model = load_model(MODEL_PATH, custom_objects=dependencies)

def predict_label_and_recommendation(img_path):
    """
    Loads image, runs prediction on the loaded model, returns:
      (predicted_label_text, predicted_index, recommendation_text, raw_probs)
    """
    # Use the same preprocessing you used during training
    test_image = image.load_img(img_path, target_size=(28, 28))  # keep original size if model expects different
    test_image = image.img_to_array(test_image) / 255.0
    test_image = test_image.reshape(1, 28, 28, 3)

    predict_x = model.predict(test_image)
    classes_x = np.argmax(predict_x, axis=1)
    idx = int(classes_x[0])
    label_text = verbose_name.get(idx, "Unknown")
    recommendation = treatment_recommendations.get(idx, "No recommendation available.")

    return label_text, idx, recommendation, predict_x.flatten()

@app.route("/")
@app.route("/first")
def first():
    return render_template('first.html')

@app.route("/login")
def login():
    return render_template('login.html')

@app.route("/index", methods=['GET', 'POST'])
def index():
    return render_template("index.html")


@app.route("/submit", methods=['GET', 'POST'])
def get_output():
    prediction = None
    img_path = None
    probs = None
    if request.method == 'POST':
        if 'my_image' not in request.files:
            return render_template("prediction.html", prediction="No file part", img_path=None)

        img = request.files['my_image']
        if img.filename == '':
            return render_template("prediction.html", prediction="No selected file", img_path=None)

        # Save uploaded file to static tests directory (ensure directory exists and has write permission)
        tests_dir = os.path.join(app.root_path, "static", "tests")
        os.makedirs(tests_dir, exist_ok=True)
        img_path = os.path.join(tests_dir, img.filename)
        img.save(img_path)

        label_text, idx, recommendation, raw_probs = predict_label_and_recommendation(img_path)
        prediction = {
            "label": label_text,
            "class_index": idx,
            "recommendation": recommendation,
            "raw_probabilities": raw_probs.tolist()
        }

    # Render prediction page (adjust template to show recommendation)
    return render_template("prediction.html", prediction=prediction, img_path=img_path)


if __name__ == '__main__':
    app.run(debug=True)
# Triggering reloader to pick up Pillow installation
