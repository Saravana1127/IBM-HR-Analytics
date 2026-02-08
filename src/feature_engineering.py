def feature_target_split(df):
    X = df.drop('Attrition', axis=1)
    y = df['Attrition']
    return X, y
