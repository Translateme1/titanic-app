import json
from pathlib import Path
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (accuracy_score,
 classification_report,
 confusion_matrix,
 mean_absolute_error,
 r2_score,
 root_mean_squared_error)
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).parent
DATA = ROOT / "data" / "train.csv"
MODELS = ROOT / "models"

CLF_FEATURES = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]
TARGET = "Survived"

df = pd.read_csv(DATA)
df = df[CLF_FEATURES + [TARGET]].dropna()

X = pd.get_dummies(df[CLF_FEATURES], columns=["Sex", "Embarked"], dtype=int)
y = df[TARGET]


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)


clf = RandomForestClassifier(random_state=42)
clf.fit(X_train, y_train)


y_pred = clf.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"accuracy: {accuracy:.4f}")
print(classification_report(y_test, y_pred))
print(confusion_matrix(y_test, y_pred))


joblib.dump(clf, MODELS / "titanic.joblib")


model = joblib.load(MODELS / "titanic.joblib")
new_passenger = pd.DataFrame([{
    "Pclass": 1,
    "Sex": "female",
    "Age": 29.0,
    "SibSp": 0,
    "Parch": 0,
    "Fare": 100.0,
    "Embarked": "S",
}])
X_new = pd.get_dummies(new_passenger, dtype=int)
X_new = X_new.reindex(columns=model.feature_names_in_, fill_value=0)
print("new passenger ->", model.predict(X_new)[0])