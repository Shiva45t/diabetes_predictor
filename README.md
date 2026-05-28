# 🩺 DiabetesIQ — Diabetes Risk Prediction Tool

A machine learning web application that predicts diabetes risk using clinical data from the **Pima Indians Diabetes Dataset**.

**Live Demo** → *(paste your Streamlit Cloud URL here after deploying)*

---

## 📸 Features

- **Random Forest Classifier** with GridSearchCV hyperparameter tuning
- **~79% accuracy**, ROC-AUC ~0.84 on held-out test set
- Interactive **Streamlit web UI** with real-time predictions
- Clinical metric cards (BMI category, glucose status, blood pressure)
- Probability confidence breakdown for each prediction
- Clean dark-themed UI — portfolio-ready

---

## 🛠 Tech Stack

| Layer | Tool |
|-------|------|
| Language | Python 3.10+ |
| ML | Scikit-learn |
| Data | Pandas, NumPy |
| Web UI | Streamlit |
| Dataset | Pima Indians Diabetes (UCI / Kaggle) |

---

## 🚀 Run Locally

```bash
# 1. Clone the repo
git clone https://github.com/YOUR_USERNAME/diabetes-predictor.git
cd diabetes-predictor

# 2. Install dependencies
pip install -r requirements.txt

# 3. Train the model (downloads dataset automatically)
python train_model.py

# 4. Launch the app
streamlit run app.py
```

---

## ☁️ Deploy on Streamlit Cloud (Free)

1. Push this repo to GitHub (model `.pkl` files are included)
2. Go to [share.streamlit.io](https://share.streamlit.io) → sign in with GitHub
3. Click **"New app"** → select your repo → set `app.py` as the main file
4. Click **Deploy** — you get a free public URL instantly

---

## 📊 Model Performance

| Metric | Score |
|--------|-------|
| Accuracy | ~79% |
| ROC-AUC | ~0.84 |
| CV Accuracy (5-fold) | ~78% |

### Feature Importances (approx.)
1. Glucose — most predictive
2. BMI
3. Age
4. Diabetes Pedigree Function
5. Insulin

---

## 📁 Project Structure

```
diabetes-predictor/
├── app.py               # Streamlit web app
├── train_model.py       # Training + evaluation script
├── requirements.txt     # Python dependencies
├── .streamlit/
│   └── config.toml      # UI theme config
├── model/
│   ├── diabetes_model.pkl
│   └── scaler.pkl
└── README.md
```

---

## ⚠️ Disclaimer

This project is built for **educational and portfolio purposes only**.
It does not constitute medical advice and should not be used for clinical decisions.

---

*Built with Python & Streamlit · Dataset: UCI ML Repository*

---

## 👥 Collaborators

| Name |
|------|
| Ayushman Senapati |
| Apoorva Pattnaik |
