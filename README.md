
# AI Spam Email & SMS Classifier

An end-to-end machine learning application that
classifies text messages as Spam or Ham.

## Features

- Automated dataset downloading
- Text preprocessing using TF-IDF
- Logistic Regression classification
- Model evaluation and reporting
- Interactive Streamlit application
- Automated unit tests

## Technology Stack

- Python
- Pandas
- Scikit-learn
- TF-IDF
- Logistic Regression
- Streamlit
- Git and GitHub

## Project Architecture

ai-spam-classifier/
├── app.py
├── requirements.txt
├── src/
│   ├── train.py
│   └── predict.py
├── data/
├── models/
└── tests/

## Installation

Clone the repository:

git clone YOUR_GITHUB_REPOSITORY_URL

cd ai-spam-classifier

Install dependencies:

pip install -r requirements.txt

## Train the Model

python -m src.train

## Run the Application

streamlit run app.py

## Run Tests

pytest -v

## Dataset

SMS Spam Collection Dataset
UCI Machine Learning Repository

https://archive.ics.uci.edu/dataset/228/sms+spam+collection

## Machine Learning Approach

1. Load and clean SMS data.
2. Convert text into numerical features using TF-IDF.
3. Train a Logistic Regression classifier.
4. Evaluate using accuracy, precision, recall and F1-score.
5. Save the trained model.
6. Predict new messages through a Streamlit interface.

## Disclaimer

Predictions are probabilistic and should not be
treated as definitive security decisions.

## Author

YOUR NAME
