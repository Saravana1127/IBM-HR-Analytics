import pandas as pd
from sklearn.preprocessing import LabelEncoder

def load_and_clean_data(path):
    df = pd.read_csv(path)

    # Drop unnecessary columns
    drop_cols = ['EmployeeNumber', 'EmployeeCount', 'Over18', 'StandardHours']
    df.drop(columns=drop_cols, inplace=True)

    # Encode target
    df['Attrition'] = df['Attrition'].map({'Yes': 1, 'No': 0})

    # Encode categorical features
    le = LabelEncoder()
    for col in df.select_dtypes(include='object').columns:
        df[col] = le.fit_transform(df[col])

    return df
