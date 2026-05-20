# 🎭 Emotion Detection from Text — NLP Project

A machine learning web application that detects **6 human emotions** from text using Natural Language Processing (NLP) techniques. Built with Python, Scikit-learn, and Streamlit.
<img width="1763" height="844" alt="Screenshot_20-5-2026_123020_localhost" src="https://github.com/user-attachments/assets/181670be-7282-40de-83c6-8e2a27d75aa6" />
<img width="1763" height="844" alt="Screenshot_20-5-2026_123039_localhost" src="https://github.com/user-attachments/assets/8163f9f6-aab0-4374-83d9-9f49bcac9629" />
<img width="1899" height="897" alt="Screenshot 2026-05-20 123418" src="https://github.com/user-attachments/assets/6f247bda-e20e-45f9-8f14-4ddf86da6706" />

## 🔍 What It Does

Type any sentence and the app will predict which of these 6 emotions it expresses:

| Emotion | Example |
|---------|---------|
| 😢 Sadness | "I miss my old friends so much" |
| 😠 Anger | "I am furious about what happened" |
| ❤️ Love | "I adore spending time with you" |
| 😲 Surprise | "I cannot believe this just happened" |
| 😨 Fear | "I am terrified of the dark" |
| 😄 Joy | "This is the best day of my life" |

---

## 🧠 How It Works

### NLP Pipeline
```
Raw Text
   ↓
Lowercasing
   ↓
Remove Punctuation, Numbers, Emojis
   ↓
Stopword Removal (NLTK)
   ↓
Bag of Words Vectorization (CountVectorizer)
   ↓
Logistic Regression (multi-class)
   ↓
Predicted Emotion + Confidence %
```

### Models Trained & Compared
- Naive Bayes (BOW)
- Naive Bayes (TF-IDF)
- **Logistic Regression (BOW)** ✅ ← best accuracy, used in app
- Logistic Regression (TF-IDF)

---

## 📁 Project Structure

```
NLP Project/
├── app.py                      # Streamlit web application
├── project_nlp.ipynb           # Full training notebook
├── train.txt                   # Dataset (text;emotion format)
├── models/
│   ├── logistic_bow_model.joblib   # Trained model
│   ├── bow_vectorizer.joblib       # Fitted CountVectorizer
│   └── emotion_labels.joblib       # Label mapping
├── templates/
├── static/
└── venv/
```

---

## 🚀 Run Locally

### 1. Clone the repository
```bash
git clone https://github.com/your-username/nlp-emotion-detection.git
cd nlp-emotion-detection
```

### 2. Create and activate virtual environment
```bash
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Mac/Linux
```

### 3. Install dependencies
```bash
pip install streamlit scikit-learn nltk joblib pandas numpy
```

### 4. Download NLTK data
```python
import nltk
nltk.download('stopwords')
nltk.download('punkt_tab')
```

### 5. Run the app
```bash
streamlit run app.py
```

Open your browser at `http://localhost:8501`

---

## 📊 Dataset

- **Source:** `train.txt` — semicolon-separated file with `text;emotion` format
- **Classes:** sadness, anger, love, surprise, fear, joy
- **Preprocessing:** lowercasing, punctuation removal, stopword removal, tokenization

---

## 🛠️ Tech Stack

| Tool | Purpose |
|------|---------|
| Python | Core language |
| Pandas & NumPy | Data handling |
| NLTK | Tokenization & stopwords |
| Scikit-learn | ML models & vectorizers |
| Joblib | Model serialization |
| Streamlit | Web UI |
| Matplotlib & Seaborn | Data visualization |

---

## 📸 App Preview

> The app shows the predicted emotion with a confidence score and a probability bar for all 6 emotions.

---

## 🙋 Author

**Mathakiya Amal**
- LinkedIn: https://www.linkedin.com/in/mathakiya-amal-619b11321/
---

## 📄 License

This project is open source and available under the [MIT License](LICENSE).
