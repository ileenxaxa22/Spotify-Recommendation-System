# BLOCK 7: LOAD CLEANED DATA AND PREPARE LABELS
import sys
print(sys.executable)

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# 1. Load cleaned Kaggle data
df = pd.read_csv("kaggle_cleaned.csv")
print("Loaded cleaned data. Shape:", df.shape)

# 2️⃣ Simulate user likes/dislikes using popularity
# Songs above the median popularity → liked (1)
# Songs below → not liked (0)
df["liked"] = (df["popularity"] >= df["popularity"].median()).astype(int)
print("Simulated user likes/dislikes based on popularity. :) ")

# 3️⃣ Extract PCA feature columns and target label
X = df[[f'pca_{i+1}' for i in range(5)]]
y = df["liked"]

# 4️⃣ Split data into train and test sets (80/20)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("Data split into train and test sets. <3")
print("Training samples:", X_train.shape[0])
print("Testing samples:", X_test.shape[0])
print("Target distribution in training set:\n", y_train.value_counts(normalize=True))

# BLOCK 8: TRAIN RANDOM FOREST CLASSIFIER 🎵
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
# 1️⃣ Initialize Random Forest Classifier
rf_model = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    random_state=42,
    class_weight='balanced'
)

# 2️⃣ Train the model
rf_model.fit(X_train, y_train)
print("Random Forest model trained. <3 ")

# 3️⃣ Evaluate the model on the test set
y_pred = rf_model.predict(X_test)

# 4️⃣ Evaluate accuracy
accuracy = accuracy_score(y_test, y_pred)
print(f"Model Accuracy on test set: {accuracy:.4f}")

# 5️⃣ Detailed classification report
print("\n📊 Classification Report:")
print(classification_report(y_test, y_pred, target_names=["Not Liked", "Liked"]))

# BLOCK 9: MODEL EVALUATION & SAVE 🔍
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# 1️⃣ Feature Importance (from PCA features)
importances = rf_model.feature_importances_
indices = np.argsort(importances)[::-1]
feature_names = [f'pca_{i+1}' for i in range(5)]

plt.figure(figsize=(8, 5))
sns.barplot(x=importances[indices], y=np.array(feature_names)[indices])
plt.title("Feature Importances from Random Forest(TOP PCA features)")
plt.xlabel("Importance Score")
plt.ylabel("PCA Features")  
plt.show() 

# 2️⃣ Save trained model
model_path = "rf_spotify_model.joblib"
joblib.dump(rf_model, model_path)
print(f"😁Trained model saved to {model_path}. <3 ")

# 3️⃣ Test reloading model
loaded_model = joblib.load(model_path)
print("🔁 Model reloaded and ready to use!")
