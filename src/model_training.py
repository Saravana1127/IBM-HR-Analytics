import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from data_preprocessing import load_and_clean_data
from feature_engineering import feature_target_split

DATA_PATH = "../data/raw/WA_Fn-UseC_-HR-Employee-Attrition.csv"
MODEL_PATH = "../models/best_attrition_model.pkl"

def train_model():
    df = load_and_clean_data(DATA_PATH)
    X, y = feature_target_split(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced"
    )
    model.fit(X_train, y_train)

    joblib.dump(model, MODEL_PATH)
    print("✅ Model trained and saved successfully")

if __name__ == "__main__":
    train_model()
