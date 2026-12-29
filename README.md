# AI Fever Guard System

A complete educational web-project prototype built with Python, Flask, scikit-learn, HTML/CSS and SQLite.

## Features
- Patient input: age, body temperature, heart rate and SpO2
- Symptom selection: cough, headache and fatigue
- Random Forest fever-risk estimate (Low / Moderate / High)
- Safety-oriented guidance text
- Local SQLite reading history
- Responsive dashboard

## Requirements
- Python 3.9 or newer
- pip

## Run on Windows
1. Extract the ZIP file.
2. Open Command Prompt in the extracted `AI_Fever_Guard_System` folder.
3. Create a virtual environment:

   ```bash
   python -m venv venv
   venv\Scripts\activate
   ```

4. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

5. Start the application:

   ```bash
   python app.py
   ```

6. Open `http://127.0.0.1:5000` in your browser.

## Run on macOS / Linux
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python app.py
```

## Project structure
```text
AI_Fever_Guard_System/
├── app.py
├── requirements.txt
├── README.md
├── templates/
│   ├── base.html
│   ├── index.html
│   ├── result.html
│   ├── history.html
│   └── about.html
└── static/
    └── style.css
```

The first run trains and saves a demonstration model as `fever_model.joblib`. The database `fever_guard.db` is created automatically after launch.

## Important medical disclaimer
This is a student/academic demonstration, not a medical device. The classifier is trained on synthetic data created by the program and is not clinically validated. Its probability is not a real-world probability of illness. It must not be used for diagnosis, treatment, triage, or emergency decisions. Seek qualified medical care for health concerns; emergency symptoms require urgent professional help.
