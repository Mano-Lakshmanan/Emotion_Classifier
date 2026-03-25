import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

# Download necessary NLTK data
def download_nltk_data():
    """Download required NLTK resources."""
    nltk.download('punkt')
    nltk.download('punkt_tab')
    nltk.download('stopwords')
    nltk.download('wordnet')
    nltk.download('omw-1.4')
    nltk.download('vader_lexicon')

class TextPreprocessor:
    """Preprocesses text for sentiment analysis."""
    
    def __init__(self):
        download_nltk_data()
        self.stop_words = set(stopwords.words('english'))
        self.lemmatizer = WordNetLemmatizer()

    def clean_text(self, text: str) -> str:
        """
        Cleans the input text by:
        1. Converting to lowercase.
        2. Removing punctuation.
        3. Removing numbers.
        4. Removing URLs.
        """
        if not isinstance(text, str):
            return ""
            
        # Lowercase
        text = text.lower()
        
        # Remove URLs
        text = re.sub(r'https?://\S+|www\.\S+', '', text)
        
        # Remove HTML tags (if any)
        text = re.sub(r'<.*?>', '', text)
        
        # Remove punctuation
        text = text.translate(str.maketrans('', '', string.punctuation))
        
        # Remove numbers
        text = re.sub(r'\d+', '', text)
        
        # Remove extra whitespace
        text = " ".join(text.split())
        
        return text

    def preprocess(self, text: str) -> str:
        """Full preprocessing pipeline: cleaning, tokenization, stopword removal, lemmatization."""
        cleaned_text = self.clean_text(text)
        
        # Tokenize (using words)
        tokens = word_tokenize(cleaned_text)
        
        # Remove stopwords and lemmatize
        tokens = [self.lemmatizer.lemmatize(word) for word in tokens if word not in self.stop_words]
        
        return " ".join(tokens)

if __name__ == "__main__":
    preprocessor = TextPreprocessor()
    test_text = "I am absolutely loving this! It's the best sentiment analysis tool ever 😃. Visit https://antigravity.ai"
    result = preprocessor.preprocess(test_text)
    print(f"Original: {test_text}")
    print(f"Processed: {result}")
