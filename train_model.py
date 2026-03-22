import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import joblib
import os
from feature_extractor import extract_features

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "phishing_dataset.csv")
MODEL_PATH = os.path.join(BASE_DIR, "model.pkl")

# Load dataset
data = pd.read_csv(DATA_PATH)

# Extract features
X = data["url"].apply(extract_features).tolist()
y = data["label"]

# Train model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X, y)

# Save model
joblib.dump(model, MODEL_PATH)

print("✅ Model trained and saved successfully")