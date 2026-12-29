from flask import Flask, render_template, request, redirect, url_for, flash
from datetime import datetime
import sqlite3
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import joblib
import os

APP_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(APP_DIR, "fever_guard.db")
MODEL_PATH = os.path.join(APP_DIR, "fever_model.joblib")

app = Flask(__name__)
app.secret_key = "change-this-secret-key"

FEATURES = ["temperature", "age", "heart_rate", "spo2", "cough", "headache", "fatigue"]

def initialize_database():
    with sqlite3.connect(DB_PATH) as con:
        con.execute("""
            CREATE TABLE IF NOT EXISTS readings (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                name TEXT NOT NULL,
                temperature REAL NOT NULL,
                age INTEGER NOT NULL,
                heart_rate INTEGER NOT NULL,
                spo2 INTEGER NOT NULL,
                cough INTEGER NOT NULL,
                headache INTEGER NOT NULL,
                fatigue INTEGER NOT NULL,
                risk TEXT NOT NULL,
                probability REAL NOT NULL,
                advice TEXT NOT NULL
            )
        """)

def train_demo_model():
    """Train a demonstration classifier on synthetic data.
    This is an educational prototype, not a clinically validated model.
    """
    rng = np.random.default_rng(42)
    n = 2500
    temp = rng.normal(37.1, 1.0, n).clip(34.5, 41.5)
    age = rng.integers(1, 90, n)
    hr = rng.normal(82, 17, n).clip(45, 160)
    spo2 = rng.normal(97, 2.0, n).clip(82, 100)
    cough = rng.integers(0, 2, n)
    headache = rng.integers(0, 2, n)
    fatigue = rng.integers(0, 2, n)
    # Synthetic labels are generated from simple illustrative rules.
    score = (temp >= 38.0)*2.2 + (temp >= 39.0)*1.3 + (spo2 < 94)*2.0
    score += (hr > 110)*0.8 + cough*0.35 + headache*0.25 + fatigue*0.35
    score += (age < 5)*0.25 + (age >= 65)*0.25
    y = (score >= 2.2).astype(int)
    X = np.column_stack([temp, age, hr, spo2, cough, headache, fatigue])
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    model = RandomForestClassifier(n_estimators=160, max_depth=8, random_state=42)
    model.fit(X_train, y_train)
    accuracy = accuracy_score(y_test, model.predict(X_test))
    joblib.dump(model, MODEL_PATH)
    return model, accuracy

def get_model():
    if os.path.exists(MODEL_PATH):
        return joblib.load(MODEL_PATH), None
    return train_demo_model()

def get_advice(risk, temp, spo2):
    if spo2 < 90 or temp >= 40:
        return ("Seek urgent medical attention now. This prototype cannot assess emergencies; "
                "contact local emergency services or a qualified clinician.")
    if risk == "High":
        return ("Contact a qualified healthcare professional promptly, especially if symptoms "
                "are worsening. Rest and maintain fluids if safe for you.")
    if risk == "Moderate":
        return ("Monitor temperature and symptoms, rest, and drink fluids. Seek medical advice "
                "if symptoms persist, worsen, or you are concerned.")
    return ("Continue routine monitoring and follow normal health precautions. Seek medical "
            "advice if new or worsening symptoms develop.")

initialize_database()
model, model_accuracy = get_model()

@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        try:
            name = request.form.get("name", "").strip() or "Guest"
            temperature = float(request.form["temperature"])
            age = int(request.form["age"])
            heart_rate = int(request.form["heart_rate"])
            spo2 = int(request.form["spo2"])
            cough = int("cough" in request.form)
            headache = int("headache" in request.form)
            fatigue = int("fatigue" in request.form)
            if not (34 <= temperature <= 43 and 0 <= age <= 120 and
                    25 <= heart_rate <= 240 and 50 <= spo2 <= 100):
                raise ValueError("Please enter values within the displayed ranges.")
            x = np.array([[temperature, age, heart_rate, spo2, cough, headache, fatigue]])
            probability = float(model.predict_proba(x)[0][1])
            if spo2 < 90 or temperature >= 40:
                risk = "High"
            elif probability >= 0.65 or temperature >= 38.5:
                risk = "High"
            elif probability >= 0.35 or temperature >= 37.8:
                risk = "Moderate"
            else:
                risk = "Low"
            advice = get_advice(risk, temperature, spo2)
            with sqlite3.connect(DB_PATH) as con:
                con.execute("""
                    INSERT INTO readings
                    (created_at,name,temperature,age,heart_rate,spo2,cough,headache,fatigue,risk,probability,advice)
                    VALUES (?,?,?,?,?,?,?,?,?,?,?,?)
                """, (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), name, temperature,
                      age, heart_rate, spo2, cough, headache, fatigue, risk, probability, advice))
            return render_template("result.html", name=name, temperature=temperature,
                                   risk=risk, probability=probability, advice=advice,
                                   spo2=spo2, heart_rate=heart_rate)
        except (ValueError, KeyError) as exc:
            flash(str(exc) or "Please check the entered values.")
            return redirect(url_for("index"))
    return render_template("index.html", accuracy=model_accuracy)

@app.route("/history")
def history():
    with sqlite3.connect(DB_PATH) as con:
        con.row_factory = sqlite3.Row
        rows = con.execute("SELECT * FROM readings ORDER BY id DESC LIMIT 100").fetchall()
    return render_template("history.html", rows=rows)

@app.route("/about")
def about():
    return render_template("about.html")

if __name__ == "__main__":
    app.run(debug=True)
