

# 🧠 Emotion Analyzer

A Machine Learning and Natural Language Processing (NLP) project that predicts emotions expressed in textual data. The project applies text preprocessing, feature extraction and machine learning classification algorithms to identify emotions from sentences.

## 🌐 Live Demo

🚀 **Try the application here:** [Emotion Analyzer – Streamlit](https://emotion-analyzer-ma.streamlit.app/)

## 📌 Project Overview

The Emotion Analyzer is a text-based emotion classification application built using Python and Machine Learning. It analyzes textual input and predicts the emotion expressed in the text.

The project explores NLP preprocessing techniques and compares different machine learning approaches using Bag-of-Words and TF-IDF feature extraction.

## 🚀 Features

- Text-based emotion prediction
- Text preprocessing and cleaning
- Tokenization using NLTK
- Stopword removal
- Punctuation removal
- Number removal
- URL removal
- Emoji/non-ASCII character removal
- Bag-of-Words feature extraction
- TF-IDF feature extraction
- Machine Learning model comparison
- Interactive Streamlit web application

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- NLTK
- Scikit-learn
- Streamlit
- Joblib

## 📊 Dataset

The project uses a text-based emotion dataset containing **16,000 text samples** labeled with their corresponding emotions.

The dataset is loaded from `train.txt`, using a semicolon (`;`) as the separator.

The dataset contains two columns:

| Column | Description |
|---|---|
| `text` | Textual sentence or expression |
| `emotion` | Emotion label associated with the text |

## 🧹 Text Preprocessing

The following preprocessing techniques are applied to the text data:

1. **Lowercasing** – Converts text into lowercase.
2. **Punctuation Removal** – Removes punctuation marks.
3. **Number Removal** – Removes numeric characters.
4. **URL Removal** – Removes URLs from text.
5. **Emoji/Non-ASCII Removal** – Removes emoji and non-ASCII characters.
6. **Tokenization** – Splits text into individual words using NLTK.
7. **Stopword Removal** – Removes English stopwords to reduce unnecessary words.

## 🧠 Machine Learning Workflow

```text
Raw Dataset
    ↓
Data Exploration
    ↓
Text Preprocessing
    ↓
Tokenization
    ↓
Stopword Removal
    ↓
Train-Test Split (80:20)
    ↓
Feature Extraction
 ┌───────────────┐
 │  Bag-of-Words│
 │    TF-IDF    │
 └───────────────┘
    ↓
Machine Learning Models
    ↓
Model Evaluation
    ↓
Emotion Prediction
```

## 🤖 Machine Learning Models

The project explores different machine learning algorithms for emotion classification, including:

- Multinomial Naive Bayes
- Logistic Regression
- Support Vector Machine (SVM)

The models are evaluated using the extracted text features to explore their classification performance.

## 📂 Project Structure

```text
Emotion-Analyzer/
│
├── Model/
│   ├── .ipynb_checkpoints/
│   ├── project.ipynb
│   └── train.txt
│
├── anaconda_projects/
│   └── db/
│
├── app.py
├── bow_vectorizer.pkl
├── emotion_mapping.pkl
├── lr_bow_model.pkl
├── stop_words.pkl
├── requirements.txt
└── README.md
```

## 🎯 Project Objective

The objective of this project is to explore Natural Language Processing techniques and Machine Learning algorithms for emotion classification from text.

It demonstrates the complete machine learning workflow, including data exploration, text preprocessing, feature extraction, model training, evaluation, and deployment through a web-based application.

## 👨‍💻 Author

**Afzal Kabir Mahi**

- GitHub: [Afzal-22](https://github.com/Afzal-22)


