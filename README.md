# AI Spam Email & SMS Classifier

An end-to-end machine learning application that classifies text messages and emails as **Spam** or **Ham (Not Spam)** using Natural Language Processing (NLP) and Streamlit.

---

## 🌐 Live Demo

Try the AI Spam Classifier live in your browser:  
[👉 Open Streamlit App](https://ai-spam-classifier-001.streamlit.app/)

---

## 📋 GitHub Repository Description
An advanced Python-based AI Spam Detection system built with Scikit-Learn and Streamlit. It automates dataset ingestion from the UCI Machine Learning Repository, performs TF-IDF vectorization, trains a robust Logistic Regression classifier, evaluates model metrics, provides an interactive web interface for real-time inference, and includes a full test suite.

---

## 🚀 Installation Instructions

1. **Clone the Repository:**
   ```bash
   git clone https://github.com/amitkasaudhan0010/ai-spam-classifier.git
   cd ai-spam-classifier
   ```

2. **Install Dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Train the Model:**
   ```bash
   python src/train.py
   ```

4. **Run the Application:**
   ```bash
   streamlit run app.py
   ```

5. **Run Tests:**
   ```bash
   PYTHONPATH=. pytest -v
   ```

---

## 📊 Actual Model Evaluation Results

The model was trained and evaluated on the **SMS Spam Collection Dataset** (5,572 messages, 80/20 train-test split with stratification).

### **Performance Metrics**
- **Overall Accuracy:** `97.67%`
- **Macro Average F1-Score:** `0.95`
- **Weighted Average F1-Score:** `0.98`

### **Classification Report**
| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **Ham (Not Spam)** | 0.99 | 0.98 | 0.99 | 966 |
| **Spam** | 0.90 | 0.93 | 0.91 | 149 |

---

## 📈 Confusion Matrix

$$\begin{bmatrix} 951 & 15 \\ 11 & 138 \end{bmatrix}$$

- **True Negatives (TN):** `951` (Legitimate messages correctly classified as Ham)
- **False Positives (FP):** `15` (Legitimate messages incorrectly flagged as Spam)
- **False Negatives (FN):** `11` (Spam messages missed and classified as Ham)
- **True Positives (TP):** `138` (Spam messages correctly flagged)

![Confusion Matrix Placeholder](assets/confusion_matrix.png)

---

## 🧠 Machine Learning Concepts Explained

### 1. TF-IDF (Term Frequency-Inverse Document Frequency)
TF-IDF is a numerical statistic that reflects how important a word is to a document in a collection or corpus.
- **Term Frequency (TF):** Measures how frequently a term occurs in a message.
- **Inverse Document Frequency (IDF):** Measures how important a term is across the entire corpus (penalizing words like "the", "is", "at" that appear frequently in all documents).
- **Result:** Converts raw text into weighted numerical feature vectors that highlight discriminative keywords (e.g., "free", "win", "claim" for spam).

### 2. Logistic Regression
Logistic Regression is a supervised classification algorithm used to predict the probability of a categorical target variable (Binary: 0 for Ham, 1 for Spam).
- **Sigmoid Function:** Maps any real-valued number into a probability value between `0` and `1`.
- **Decision Boundary:** If the predicted probability exceeds a threshold (typically `0.5`), the message is classified as Spam; otherwise, it is classified as Ham.
- **Class Weighting:** Configured with `class_weight="balanced"` to handle dataset class imbalance effectively.

---

## 🖼️ Screenshots & Demo

### Running Application Interface
![Streamlit App Screenshot](assets/app_screenshot.png)

### Demo GIF
![Demo GIF](assets/demo.gif)

---

## Project Architecture
```
ai-spam-classifier/
├── app.py              # Streamlit interactive UI
├── requirements.txt    # Dependencies
├── README.md           # Documentation
├── .gitignore          # Git ignore rules
├── src/
│   ├── __init__.py
│   ├── train.py        # Model training & evaluation pipeline
│   └── predict.py      # Inference script
├── data/               # Raw dataset directory
├── models/             # Saved model artifacts (.joblib)
└── tests/
    └── test_predict.py # Pytest unit test suite
```

## Dataset
SMS Spam Collection Dataset — UCI Machine Learning Repository  
[View Dataset](https://archive.ics.uci.edu/dataset/228/sms+spam+collection)

## Disclaimer
Predictions are probabilistic and should not be treated as definitive security decisions.

## Author
Amit Kasaudhan
