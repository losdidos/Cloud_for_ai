import os
import time
import joblib
from flask import Flask, render_template, request

MODEL_PATH = os.getenv("MODEL_PATH", "/models/model.pkl")
app = Flask(__name__)
model = None
model_time = None


def get_model():
    
    global model, model_time
    file_time = os.path.getmtime(MODEL_PATH)
    if file_time != model_time:
        model = joblib.load(MODEL_PATH)
        model_time = file_time
    return model


@app.route("/", methods=["GET", "POST"])
def index():
    model = get_model()
    text = request.form.get("text", "")
    result = None
    if text:
        spam_chance = model.predict_proba([text])[0][1]
        result = {"label": "SPAM" if spam_chance >= 0.5 else "HAM",
                  "percent": round(spam_chance * 100, 1)}
    return render_template("index.html", text=text, result=result,
                           version=time.ctime(model_time))