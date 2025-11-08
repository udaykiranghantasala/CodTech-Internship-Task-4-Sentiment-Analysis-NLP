import pandas as pd
import numpy as np
import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB # A simple and effective NLP classifier
from sklearn.metrics import classification_report, accuracy_score
from sklearn.pipeline import Pipeline

### A. Load Data
# Note: REPLACE THIS with your actual dataset (e.g., a CSV of reviews/tweets)
data = {
    'review': [
        "This movie was absolutely amazing and highly recommended!",
        "The product arrived broken; completely disappointed and wasted money.",
        "It's a decent service, nothing special, just average.",
        "Best purchase ever! The quality is superb.",
        "Worst experience, will never buy again.",
        "The software update fixed some bugs, slightly better now."
    ],
    'sentiment': ['positive', 'negative', 'neutral', 'positive', 'negative', 'neutral']
}
df = pd.DataFrame(data)

print("Initial Dataset:")
print(df.head())

# Define features (X) and target (y)
X = df['review']
y = df['sentiment']

stop_words = set(stopwords.words('english'))

def preprocess_text(text):
    """Cleans, tokenizes, removes stop words, and joins tokens."""
    # 1. Lowercasing
    text = text.lower()
    
    # 2. Remove punctuation and special characters
    text = re.sub(r'[^a-z\s]', '', text)
    
    # 3. Tokenization
    tokens = word_tokenize(text)
    
    # 4. Remove Stop Words
    tokens = [w for w in tokens if not w in stop_words]
    
    # Note: For production-grade models, you would also use Lemmatization or Stemming here.
    
    # 5. Join tokens back into a single string
    return " ".join(tokens)

# Apply preprocessing to the entire review column
df['cleaned_review'] = df['review'].apply(preprocess_text)

print("\nPreprocessed Data Sample:")
print(df[['review', 'cleaned_review']].head())

### A. Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    df['cleaned_review'], 
    y, 
    test_size=0.3, 
    random_state=42,
    stratify=y # Important for balanced target classes
)

print(f"\nTraining Samples: {len(X_train)}, Testing Samples: {len(X_test)}")

### B. Define the Model Pipeline
# 1. TfidfVectorizer: Converts text into a matrix of TF-IDF features (numerical representation)
# 2. MultinomialNB: The classifier model
model_pipeline = Pipeline([
    ('vectorizer', TfidfVectorizer(max_features=1000)), # Limiting features to prevent sparsity
    ('classifier', MultinomialNB())
])

print("\n--- Starting Model Training ---")
model_pipeline.fit(X_train, y_train)
print("Model Training Complete.")


### A. Make Predictions
y_pred = model_pipeline.predict(X_test)

### B. Model Evaluation
print("\n--- Model Evaluation ---")

accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy Score: {accuracy:.4f}")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

### C. Insight Derivation
print("\n--- Insights from Sentiment Analysis ---")

# 1. Model Confidence: The accuracy score indicates the model's reliability.
print(f"1. Model Performance: The model achieved an accuracy of {accuracy:.2%} on unseen data.")

# 2. Sample Prediction Insight (Actionable Example)
# Use the trained model to predict sentiment on a new, unseen piece of text.
new_review = ["The delivery was fast but the food was cold, mixed feelings."]
predicted_sentiment = model_pipeline.predict(new_review)[0]

print(f"\n2. New Text Prediction: '{new_review[0]}' -> Predicted Sentiment: '{predicted_sentiment.upper()}'")

# 3. Feature Importance (Basic Insight)
# You can inspect the feature weights (words) that drive the classification.
# For Naive Bayes, this is complex, but for Logistic Regression, you'd check coefficients.
# Example Insight: The words 'disappointed', 'worst', and 'broken' are strongly associated with negative sentiment.

print("\n--- Task 4 Complete ---")
print("The notebook successfully demonstrated Text Preprocessing, TF-IDF Feature Extraction, Naive Bayes Model Implementation, and performance Evaluation.")


















































































































