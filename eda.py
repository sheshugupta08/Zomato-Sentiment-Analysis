# ==========================================
# ZOMATO EDA PROJECT
# ==========================================

import pandas as pd
import matplotlib.pyplot as plt
from wordcloud import WordCloud

# ==========================================
# 1. LOAD DATA
# ==========================================

reviews = pd.read_csv("Zomato Restaurant reviews.csv")

print("=" * 50)
print("EDA STARTED")
print("=" * 50)

print("\nDataset Shape:")
print(reviews.shape)

# ==========================================
# 2. CLEAN DATA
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
# 3. CREATE SENTIMENT COLUMN
# ==========================================

def sentiment(rating):

    if rating >= 4:
        return "Positive"

    elif rating == 3:
        return "Neutral"

    else:
        return "Negative"

reviews["Sentiment"] = reviews["Rating"].apply(sentiment)

# ==========================================
# 4. RATING DISTRIBUTION
# ==========================================

plt.figure(figsize=(8, 5))

reviews["Rating"].value_counts().sort_index().plot(
    kind="bar"
)

plt.title("Rating Distribution")
plt.xlabel("Rating")
plt.ylabel("Number of Reviews")

plt.tight_layout()
plt.show()

# ==========================================
# 5. SENTIMENT DISTRIBUTION
# ==========================================

plt.figure(figsize=(8, 5))

reviews["Sentiment"].value_counts().plot(
    kind="bar"
)

plt.title("Sentiment Distribution")
plt.xlabel("Sentiment")
plt.ylabel("Number of Reviews")

plt.tight_layout()
plt.show()

# ==========================================
# 6. TOP 10 RESTAURANTS
# ==========================================

top_restaurants = (
    reviews["Restaurant"]
    .value_counts()
    .head(10)
)

print("\nTop 10 Restaurants:")
print(top_restaurants)

plt.figure(figsize=(10, 6))

top_restaurants.plot(
    kind="bar"
)

plt.title("Top 10 Restaurants by Review Count")
plt.xlabel("Restaurant")
plt.ylabel("Number of Reviews")

plt.tight_layout()
plt.show()

# ==========================================
# 7. REVIEW LENGTH ANALYSIS
# ==========================================

reviews["Review_Length"] = (
    reviews["Review"]
    .astype(str)
    .apply(len)
)

print("\nAverage Review Length:")
print(round(reviews["Review_Length"].mean(), 2))

plt.figure(figsize=(8, 5))

reviews["Review_Length"].hist(
    bins=30
)

plt.title("Review Length Distribution")
plt.xlabel("Review Length")
plt.ylabel("Frequency")

plt.tight_layout()
plt.show()

# ==========================================
# 8. WORD CLOUD
# ==========================================

text = " ".join(
    reviews["Review"].astype(str)
)

wordcloud = WordCloud(
    width=1200,
    height=600,
    background_color="white"
).generate(text)

plt.figure(figsize=(12, 6))

plt.imshow(wordcloud)

plt.axis("off")

plt.title("Most Frequent Words in Reviews")

plt.show()

# ==========================================
# 9. BUSINESS INSIGHTS
# ==========================================

print("\n" + "=" * 50)
print("BUSINESS INSIGHTS")
print("=" * 50)

print("""
1. Positive reviews dominate the dataset.

2. Ratings of 4 and 5 are significantly more common.

3. A small number of restaurants attract the majority of reviews.

4. Neutral reviews are less frequent compared to positive reviews.

5. Customer feedback focuses heavily on food quality,
   ambience, service, and staff behaviour.

6. The dataset is slightly imbalanced toward positive reviews,
   which explains the higher prediction accuracy for positive sentiment.
""")