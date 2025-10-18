import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
import kagglehub
import os

# Step 1: Download dataset automatically from Kaggle
print("📥 Downloading dataset from Kaggle...")
path = kagglehub.dataset_download("uciml/sms-spam-collection-dataset")
print("✅ Dataset downloaded to:", path)

# Step 2: Locate the actual CSV file inside the folder
file_path = os.path.join(path, "spam.csv")

# Step 3: Load dataset
df = pd.read_csv(file_path, encoding="latin-1")[["v1", "v2"]]
df.columns = ["label", "message"]

# Step 4: Preprocess
df["label"] = df["label"].map({"ham": 0, "spam": 1})

# Step 5: Split data
X_train, X_test, y_train, y_test = train_test_split(df["message"], df["label"], test_size=0.2, random_state=42)

# Step 6: Train model
vectorizer = CountVectorizer()
X_train_vec = vectorizer.fit_transform(X_train)

model = MultinomialNB()
model.fit(X_train_vec, y_train)

# Step 7: Save model and vectorizer
os.makedirs("model", exist_ok=True)
joblib.dump(model, "model/spam_model.pkl")
joblib.dump(vectorizer, "model/vectorizer.pkl")

print("🎯 Model trained and saved successfully!")
