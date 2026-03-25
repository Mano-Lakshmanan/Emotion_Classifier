from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from pprint import pprint

class LexiconModel:
    """Uses VADER lexicon for rule-based sentiment analysis."""
    
    def __init__(self):
        self.analyzer = SentimentIntensityAnalyzer()
        
    def analyze_sentiment(self, text: str):
        """Analyze text using VADER and return scores."""
        scores = self.analyzer.polarity_scores(text)
        
        # Determine human-readable label based on the compound score (-1 to 1)
        compound = scores['compound']
        
        if compound >= 0.05:
            label = "Positive"
        elif compound <= -0.05:
            label = "Negative"
        else:
            label = "Neutral"
            
        return {
            'label': label,
            'scores': scores
        }

if __name__ == "__main__":
    model = LexiconModel()
    test_texts = [
        "I am so happy with this service! It works like a charm.",
        "This is the worst experience I've ever had. Terrible support.",
        "The project is going okay, some progress made."
    ]
    
    for text in test_texts:
        sentiment = model.analyze_sentiment(text)
        print(f"Text: {text}")
        print(f"Sentiment: {sentiment['label']} (Compound Score: {sentiment['scores']['compound']})")
        print("-" * 30)
