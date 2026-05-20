import streamlit as st
import joblib
import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

for resource, path in [('stopwords','corpora/stopwords'),('punkt_tab','tokenizers/punkt_tab')]:
    try:
        nltk.data.find(path)
    except LookupError:
        nltk.download(resource)

EMOTION_CONFIG = {
    'sadness':  {'emoji': '😢', 'color': '#4A90D9'},
    'anger':    {'emoji': '😠', 'color': '#E74C3C'},
    'love':     {'emoji': '❤️',  'color': '#E91E8C'},
    'surprise': {'emoji': '😲', 'color': '#F39C12'},
    'fear':     {'emoji': '😨', 'color': '#8E44AD'},
    'joy':      {'emoji': '😄', 'color': '#2ECC71'},
}

sw = set(stopwords.words('english'))

def remove_punctuations(text):
    return text.translate(str.maketrans('', '', string.punctuation))

def remove_numbers(text):
    return re.sub(r'\d+', '', text)

def remove_emoji(text):
    emoji_pattern = re.compile(
        "[\U0001F600-\U0001F64F\U0001F300-\U0001F5FF"
        "\U0001F680-\U0001F6FF\U0001F1E0-\U0001F1FF"
        "\U00002702-\U000027B0\U000024C2-\U0001F251]+",
        flags=re.UNICODE)
    return emoji_pattern.sub(r'', text)

def preprocess(text):
    text = text.lower()
    text = remove_punctuations(text)
    text = remove_numbers(text)
    text = remove_emoji(text)
    words = word_tokenize(text)
    text = ' '.join([w for w in words if w not in sw])
    return text

@st.cache_resource
def load_resources():
    model      = joblib.load('models/logistic_bow_model.joblib')
    vectorizer = joblib.load('models/bow_vectorizer.joblib')
    labels     = joblib.load('models/emotion_labels.joblib')   # correct mapping from training
    return model, vectorizer, labels

model, vectorizer, EMOTION_LABELS = load_resources()

st.set_page_config(page_title="Emotion Detector", page_icon="🎭", layout="centered")
st.markdown("""
<style>
.stApp { background-color: #0f0f1a; color: white; }
.title { text-align:center; font-size:2.5rem; font-weight:800;
         background:linear-gradient(90deg,#E91E8C,#4A90D9);
         -webkit-background-clip:text; -webkit-text-fill-color:transparent; }
.subtitle { text-align:center; color:#aaa; margin-bottom:2rem; }
.result-box { padding:1.5rem; border-radius:16px; text-align:center;
              margin-top:1.5rem; border:2px solid; }
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="title">🎭 Emotion Detector</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Powered by Logistic Regression + BOW</div>', unsafe_allow_html=True)

examples = {
    "😢 Sadness": "I miss my friends so much and feel completely alone",
    "😠 Anger":   "I am so furious about what they did, it makes me rage",
    "❤️ Love":    "I adore you and feel so warm and happy being with you",
    "😲 Surprise":"I cannot believe what just happened, this is shocking",
    "😨 Fear":    "I am terrified walking alone in the dark at night",
    "😄 Joy":     "This is the most amazing day I feel fantastic and alive",
}

st.markdown("**Try an example:**")
cols = st.columns(3)
selected = ""
for i, (label, sentence) in enumerate(examples.items()):
    if cols[i % 3].button(label, use_container_width=True):
        selected = sentence

user_input = st.text_area("Enter your text:", value=selected,
                           placeholder="Type something like: I feel so happy today...",
                           height=120)

if st.button("🔍 Predict Emotion", use_container_width=True, type="primary"):
    if user_input.strip():
        processed = preprocess(user_input)
        vec = vectorizer.transform([processed])
        prediction  = model.predict(vec)[0]
        probs       = model.predict_proba(vec)[0]
        emotion     = EMOTION_LABELS[prediction]
        cfg         = EMOTION_CONFIG.get(emotion, {'emoji':'🤔','color':'#888'})

        st.markdown(f"""
        <div class="result-box" style="border-color:{cfg['color']};background:{cfg['color']}22;">
            <div style="font-size:3rem">{cfg['emoji']}</div>
            <div style="font-size:1.8rem;font-weight:800;color:{cfg['color']}">{emotion.upper()}</div>
            <div style="color:#aaa;font-size:0.9rem">Confidence: {max(probs)*100:.1f}%</div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("#### All Emotion Probabilities")
        sorted_probs = sorted(zip(EMOTION_LABELS.values(), probs), key=lambda x: -x[1])
        for emo, prob in sorted_probs:
            c = EMOTION_CONFIG.get(emo, {'emoji':'🤔','color':'#888'})
            st.markdown(f'{c["emoji"]} **{emo.capitalize()}** — {prob*100:.1f}%')
            st.progress(float(prob))

        st.markdown(f"**Preprocessed:** `{processed}`")
    else:
        st.warning("Please enter some text first.")
