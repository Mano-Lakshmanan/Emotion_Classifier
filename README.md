# Sentiment Analysis System | NLP Project Record

A comprehensive sentiment analysis toolkit comparing lexicon-based and machine-learning approaches. This project was built to demonstrate core Natural Language Processing (NLP) techniques, from preprocessing text to training predictive models.

## 🚀 Key Features

- **Multi-Model Analysis**: Compare results from a rule-based engine (VADER) and a trained Machine Learning model (Logistic Regression).
- **Aesthetic Dashboard**: A modern, responsive web interface for real-time sentiment prediction.
- **Full NLP Pipeline**: Includes text cleaning, tokenization, lemmatization, stopword removal, and vectorization (TF-IDF).
- **Automated Training**: Built-in script to train on the NLTK Movie Review dataset (~2000 reviews).

## 🛠️ Technology Stack

- **Python**: Core logic.
- **NLTK/VADER**: Lexicon-based sentiment analysis and preprocessing resources.
- **Scikit-Learn**: TF-IDF Vectorization and Logistic Regression classifier.
- **Flask**: Web application backend.
- **Glassmorphism UI**: Modern styling with Vanilla CSS and JS.

## 📂 Project Structure

- `src/preprocess.py`: Clean and normalize text data.
- `src/lexicon_model.py`: Rule-based analysis using VADER's pre-defined dictionary.
- `src/ml_model.py`: Trained model using movie review datasets for classification.
- `app.py`: Entry point for the web dashboard.
- `static/`: Frontend assets (CSS/JS).
- `templates/`: HTML structures.

## ⚙️ How to Run

1.  **Install dependencies**:
    ```bash
    pip install -r requirements.txt
    ```
2.  **Training the model**:
    ```bash
    python src/ml_model.py
    ```
3.  **Launch the dashboard**:
    ```bash
    python app.py
    ```
4.  **Access in Browser**: Open `http://127.0.0.1:5000` to interact with the models.

---
**Created for NLP Record Documentation**
