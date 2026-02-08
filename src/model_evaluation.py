from sklearn.metrics import classification_report
from model_training import train_model
from data_preprocessing import load_and_clean_data
from feature_engineering import feature_target_split
from sklearn.model_selection import train_test_split
import joblib

def evaluate_model():
    df = load_and_clean_data("../data/raw/WA_Fn-UseC_-HR-Employee-Attrition.csv")
    X, y = feature_target_split(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = joblib.load("../models/best_attrition_model.pkl")
    y_pred = model.predict(X_test)

    print(classification_report(y_test, y_pred))

if __name__ == "__main__":
    evaluate_model()
