import os
from flask import Flask, render_template, request, jsonify
from src.preprocess import TextPreprocessor
from src.lexicon_model import LexiconModel
from src.ml_model import MLModel

app = Flask(__name__)

# Initialize preprocessor and models
preprocessor = TextPreprocessor()
lexicon_model = LexiconModel()
ml_model = MLModel()

# Try to load existing model
if not ml_model.load():
    print("Pre-trained model not found. Creating a training set...")
    ml_model.train()

@app.route('/')
def home():
    """Serves the home page."""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Predicts sentiment for both models."""
    data = request.json
    text = data.get('text', '')
    
    if not text:
        return jsonify({'error': 'No text provided'}), 400
        
    # Analyze text with Lexicon (VADER)
    lexicon_result = lexicon_model.analyze_sentiment(text)
    
    # Analyze text with ML
    ml_result = ml_model.predict(text)
    
    return jsonify({
        'lexicon': lexicon_result,
        'ml': ml_result
    })

if __name__ == '__main__':
    # Add project metadata for record
    print("Starting Sentiment Analysis Project Backend...")
    app.run(debug=True, port=5000)
