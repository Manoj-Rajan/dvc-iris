import pandas as pd
import pickle
import json
from sklearn.metrics import accuracy_score, classification_report

test = pd.read_csv("data/test.csv")
X_test = test.drop("Species", axis=1)
y_test = test["Species"]
model = pickle.load(open("model.pkl", "rb"))
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
report = classification_report(y_test, y_pred, output_dict=True)
metrics = {
    "accuracy": accuracy,
    "classification_report": report
}

with open("metrics.json", "w") as f:
    json.dump(metrics, f, indent=4)

print(f"Model accuracy: {accuracy}")
print("Classification Report:")
print(classification_report(y_test, y_pred))