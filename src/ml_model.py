import os
import joblib
import pandas as pd
import numpy as np
import nltk
from nltk.corpus import movie_reviews
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
try:
    from src.preprocess import TextPreprocessor
except ImportError:
    from preprocess import TextPreprocessor

class MLModel:
    """Uses Scikit-learn (TF-IDF + Logistic Regression) for trained sentiment analysis."""
    
    def __init__(self, model_path: str = "src/sentiment_model.pkl", vectorizer_path: str = "src/tfidf_vectorizer.pkl"):
        self.model_path = model_path
        self.vectorizer_path = vectorizer_path
        self.preprocessor = TextPreprocessor()
        self.vectorizer = TfidfVectorizer(max_features=5000)
        self.model = LogisticRegression()
        
    def _download_data(self):
        """Downloads and loads the NLTK movie_reviews dataset."""
        nltk.download('movie_reviews')
        
        # Load NLTK movie reviews as a dataframe
        documents = [(list(movie_reviews.words(fileid)), category)
                     for category in movie_reviews.categories()
                     for fileid in movie_reviews.fileids(category)]
        
        df = pd.DataFrame(documents, columns=['words', 'label'])
        df['text'] = df['words'].apply(lambda words: " ".join(words))
        
        # Clean the text using our preprocessor
        print("Cleaning data (this may take a minute)...")
        df['cleaned_text'] = df['text'].apply(self.preprocessor.preprocess)
        
        return df[['cleaned_text', 'label']]
        
    def train(self):
        """Trains the model on the NLTK movie reviews dataset."""
        df = self._download_data()
        
        X = df['cleaned_text']
        y = df['label']
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Vectorize
        print("Vectorizing data...")
        X_train_tfidf = self.vectorizer.fit_transform(X_train)
        X_test_tfidf = self.vectorizer.transform(X_test)
        
        # Train
        print("Training Logistic Regression model...")
        self.model.fit(X_train_tfidf, y_train)
        
        # Evaluate
        y_pred = self.model.predict(X_test_tfidf)
        print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
        print("Classification Report:\n", classification_report(y_test, y_pred))
        
        # Save
        print(f"Saving model to {self.model_path} and vectorizer to {self.vectorizer_path}...")
        joblib.dump(self.model, self.model_path)
        joblib.dump(self.vectorizer, self.vectorizer_path)
        
    def load(self):
        """Loads the pre-trained model and vectorizer."""
        if os.path.exists(self.model_path) and os.path.exists(self.vectorizer_path):
            self.model = joblib.load(self.model_path)
            self.vectorizer = joblib.load(self.vectorizer_path)
            return True
        return False
        
    def predict(self, text: str):
        """Predicts the sentiment of a given text."""
        # Preprocess the text
        clean = self.preprocessor.preprocess(text)
        
        # Vectorize
        tfidf = self.vectorizer.transform([clean])
        
        # Predict
        prediction = self.model.predict(tfidf)[0]
        probabilities = self.model.predict_proba(tfidf)[0]
        
        # Probability for the classes
        classes = self.model.classes_
        results = {classes[i]: probabilities[i] for i in range(len(classes))}
        
        return {
            'label': prediction,
            'probabilities': results
        }

if __name__ == "__main__":
    ml_model = MLModel()
    
    # Check if a model already exists, otherwise train it.
    if not ml_model.load():
        print("Model file not found. Starting training...")
        ml_model.train()
    
    # Test a few examples
    test_texts = [
        "This movie was an absolute masterpiece! 10/10.",
        "Terrible writing and bad acting. A total waste of time.",
        "It was okay, but I expected more from the director."
    ]
    
    print("\n--- Model Predictions ---")
    for text in test_texts:
        result = ml_model.predict(text)
        print(f"Text: {text}")
        print(f"Sentiment: {result['label']} (Probabilities: {result['probabilities']})")
        print("-" * 30)
