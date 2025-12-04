# ❤️ Heart Disease Prediction using Machine Learning

A complete ML project that predicts whether a person has heart disease based on clinical attributes.
The model is trained on the **UCI Heart Disease Dataset** and compares **Logistic Regression** and **Random Forest**, automatically selecting the best model.

The project includes:
- Data preprocessing
- Missing value handling
- Categorical encoding
- Model comparison
- Saved ML model
- A simple, beginner-friendly prediction interface

---

## 🚀 Features

- Works with the official **UCI Heart Disease dataset**
- Automatically handles:
  - Missing values  
  - Categorical features  
  - Numeric scaling (for Logistic Regression)
- Compares Logistic Regression vs Random Forest
- Saves the **best model** automatically
- Predicts heart disease with probability score
- Very easy **CLI input system** — beginner friendly!

---

## 📂 Project Structure

```
heart-disease/
├── data/
│   └── heart_disease_uci.csv
├── models/
│   └── heart_model.pkl
├── train.py
├── predict.py
├── requirements.txt
└── README.md
```

---

## 📊 Dataset

Dataset used: **Heart Disease Data Set (UCI)**  
Target column (`num`) is converted into:

```
0 = No heart disease  
1 = Heart disease present
```

---

## ⚙️ Installation

Install required dependencies:

```
pip install -r requirements.txt
```

---

## 🧠 Train the Model

Run:

```
python train.py
```

This will:
- Load dataset  
- Preprocess features  
- Train Logistic Regression & Random Forest  
- Evaluate accuracy + F1-score  
- Save the best model in the `models/` folder

---

## 🔍 Predict for a New Patient

Run:

```
python predict.py
```

The CLI will ask simple questions such as:
- Age  
- Sex (0 = female, 1 = male)  
- Chest pain level (0–3)  
- Cholesterol level  
- Blood pressure  
- And more easy numeric choices  

Then you will get a final output:
```
HIGH RISK of Heart Disease
Probability: 0.87
```
or
```
LOW RISK of Heart Disease
Probability: 0.12
```

---

## 📈 Expected Performance

- Accuracy: **85% – 90%**
- F1-score: **0.82 – 0.87**

Random Forest usually performs best on this dataset.

---

## 🧱 Future Improvements

- Add Streamlit web app  
- Visual EDA notebook  
- SHAP explainability  
- Hyperparameter tuning  

---

## 👨‍💻 Author

**Vastani Yash**  
GitHub: https://github.com/vastani001
