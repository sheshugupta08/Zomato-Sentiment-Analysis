# ==========================================
# ZOMATO SENTIMENT ANALYSIS PROJECT
# ==========================================

import pandas as pd
import re

# ==========================================
# 1. LOAD DATASET
# ==========================================

reviews = pd.read_csv("Zomato Restaurant reviews.csv")

print("=" * 50)
print("DATASET INFORMATION")
print("=" * 50)

print("\nOriginal Shape:")
print(reviews.shape)

print("\nMissing Values:")
print(reviews.isnull().sum())

# ==========================================
# 2. DATA CLEANING
# ==========================================

reviews = reviews.dropna(subset=["Review", "Rating"])

reviews["Rating"] = pd.to_numeric(
    reviews["Rating"],
    errors="coerce"
)

reviews = reviews.dropna(subset=["Rating"])

print("\nShape After Cleaning:")
print(reviews.shape)

# ==========================================
# 3. CREATE SENTIMENT LABELS
# ==========================================

def sentiment(rating):

    if rating >= 4:
        return "Positive"

    elif rating == 3:
        return "Neutral"

    else:
        return "Negative"

reviews["Sentiment"] = reviews["Rating"].apply(sentiment)

print("\nSentiment Distribution:")
print(reviews["Sentiment"].value_counts())

# ==========================================
# 4. TEXT CLEANING
# ==========================================

def clean_text(text):

    text = str(text).lower()

    # remove special characters
    text = re.sub(r'[^a-zA-Z\s]', '', text)

    # remove extra spaces
    text = re.sub(r'\s+', ' ', text).strip()

    return text

reviews["clean_review"] = reviews["Review"].apply(clean_text)

print("\nSample Review:")
print(reviews["clean_review"].iloc[0])

# ==========================================
# 5. TF-IDF FEATURE EXTRACTION
# ==========================================

from sklearn.feature_extraction.text import TfidfVectorizer

tfidf = TfidfVectorizer(max_features=5000)

X = tfidf.fit_transform(reviews["clean_review"])

y = reviews["Sentiment"]

print("\nTF-IDF Shape:")
print(X.shape)

# ==========================================
# 6. TRAIN TEST SPLIT
# ==========================================

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining Data Shape:")
print(X_train.shape)

print("\nTesting Data Shape:")
print(X_test.shape)

# ==========================================
# 7. MODEL TRAINING
# ==========================================

from sklearn.linear_model import LogisticRegression

model = LogisticRegression(max_iter=1000)

model.fit(X_train, y_train)

print("\nModel Training Complete!")

# ==========================================
# 8. PREDICTIONS
# ==========================================

y_pred = model.predict(X_test)

# ==========================================
# 9. EVALUATION
# ==========================================

from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix

accuracy = accuracy_score(y_test, y_pred)

print("\n" + "=" * 50)
print("MODEL PERFORMANCE")
print("=" * 50)

print("\nAccuracy:")
print(f"{accuracy*100:.2f}%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# ==========================================
# 10. CUSTOM REVIEW PREDICTION
# ==========================================

while True:

    review = input("\nEnter a review (or type exit): ")

    if review.lower() == "exit":
        break

    cleaned = clean_text(review)

    vector = tfidf.transform([cleaned])

    prediction = model.predict(vector)

    print("Predicted Sentiment:", prediction[0])

print("\nProgram Ended.")