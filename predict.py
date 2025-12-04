import joblib
import pandas as pd
import os

MODEL_PATH = "models/heart_model.pkl"

def load_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model not found at {MODEL_PATH}")
    print("[INFO] Loading trained model...")
    return joblib.load(MODEL_PATH)


def ask_number(prompt, valid_range=None):
    """Helper: get numeric input with range checking."""
    while True:
        try:
            value = float(input(prompt))
            if valid_range and value not in valid_range:
                print(f"❌ Please enter a value in: {valid_range}")
                continue
            return value
        except ValueError:
            print("❌ Invalid input. Enter a number.")


def collect_user_data():
    print("\n=== Enter Patient Details (simple version) ===\n")

    data = {}

    # Very simple questions – beginner-friendly
    data["age"] = ask_number("Age (years): ")

    data["sex"] = ask_number(
        "Sex (0 = Female, 1 = Male): ", valid_range=[0, 1]
    )

    data["cp"] = ask_number(
        "Chest Pain Type:\n"
        "0 = No chest pain\n"
        "1 = Mild pain\n"
        "2 = Medium pain\n"
        "3 = Severe pain\n"
        "Enter choice (0-3): ",
        valid_range=[0, 1, 2, 3]
    )

    data["trestbps"] = ask_number("Resting Blood Pressure (e.g., 120): ")

    data["chol"] = ask_number("Cholesterol level (e.g., 240): ")

    data["fbs"] = ask_number(
        "Is Blood Sugar High? (1 = Yes, 0 = No): ", valid_range=[0, 1]
    )

    data["restecg"] = ask_number(
        "ECG Result:\n"
        "0 = Normal\n"
        "1 = Abnormal\n"
        "2 = Severe abnormal\n"
        "Enter choice (0-2): ",
        valid_range=[0, 1, 2]
    )

    data["thalch"] = ask_number("Maximum Heart Rate (e.g., 150): ")

    data["exang"] = ask_number(
        "Chest Pain After Exercise? (1 = Yes, 0 = No): ", valid_range=[0, 1]
    )

    data["oldpeak"] = ask_number("Exercise Depression Level (e.g., 1.4): ")

    data["slope"] = ask_number(
        "Slope of Heart Rate:\n"
        "0 = Upward\n"
        "1 = Flat\n"
        "2 = Downward\n"
        "Enter choice (0-2): ",
        valid_range=[0, 1, 2]
    )

    data["ca"] = ask_number(
        "Number of Heart Vessels Detected (0–3): ",
        valid_range=[0, 1, 2, 3]
    )

    data["thal"] = ask_number(
        "Thalassemia Test Result:\n"
        "1 = Normal\n"
        "2 = Defect\n"
        "3 = Reversible Defect\n"
        "Enter choice (1-3): ",
        valid_range=[1, 2, 3]
    )

    return pd.DataFrame([data])


def show_prediction(pred, prob):
    print("\n=== Prediction Result ===\n")

    if pred == 1:
        print("❤️ HIGH RISK of Heart Disease")
        print(f"Probability: {prob:.2f}")
        print("\n⚠ Suggestion: Please consult a doctor.\n")
    else:
        print("💚 LOW RISK of Heart Disease")
        print(f"Probability: {prob:.2f}")
        print("\n✔ You look safe, but stay healthy!\n")


def main():
    model = load_model()

    print("\n=== Heart Disease Prediction System ===\n")

    while True:
        go = input("Press ENTER to continue or 'q' to quit: ").lower()
        if go == "q":
            print("Goodbye! 👋")
            break

        user_df = collect_user_data()

        pred = model.predict(user_df)[0]

        prob = (
            model.predict_proba(user_df)[0][1]
            if hasattr(model, "predict_proba")
            else 0
        )

        show_prediction(pred, prob)


if __name__ == "__main__":
    main()
