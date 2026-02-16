import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
import pickle

df = pd.read_csv("diabetes.csv")

cols = ["Glucose","BloodPressure","SkinThickness","Insulin","BMI"]
for col in cols:
    df[col] = df[col].replace(0, df[col].median())

X = df.drop(["Outcome","DiabetesPedigreeFunction"], axis=1)
y = df["Outcome"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = RandomForestClassifier(
    n_estimators=500,
    max_depth=8,
    min_samples_split=2,
    class_weight='balanced',
    random_state=42
)

model.fit(X_train, y_train)

preds = model.predict_proba(X_test)[:, 1]
print("Accuracy:", roc_auc_score(y_test, preds))
with open("model/diabetes_model.pkl", "wb") as f:
    pickle.dump(model, f)

print("Model saved")
