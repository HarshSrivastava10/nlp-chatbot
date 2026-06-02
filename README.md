# AI Chatbot using NLP

A retrieval-based chatbot built with Python that answers questions 
about Artificial Intelligence using classical NLP techniques.

![Python](https://img.shields.io/badge/Python-3.11-blue)
![NLTK](https://img.shields.io/badge/NLTK-3.8-green)
![scikit--learn](https://img.shields.io/badge/scikit--learn-1.4-orange)

## 📌 Overview

This chatbot uses **TF-IDF vectorization** and **Cosine Similarity** 
to find the most relevant response from a curated AI knowledge base. 
It also includes a rule-based layer for handling conversational inputs 
like greetings and farewells.

## How It Works

[User Input → Preprocessing → TF-IDF Vectorization → Cosine Similarity → Response
]

1. A corpus of text about Artificial Intelligence is loaded from `corpus/data.txt`
2. User input is preprocessed using tokenization, stop word removal and lemmatization
3. TF-IDF vectorization converts text into numerical vectors
4. Cosine similarity finds the most relevant sentence from the corpus
5. A rule-based layer handles greetings, farewells and thanks separately

## Project Structure
nlp-chatbot/
├── corpus/
│   └── data.txt        # Knowledge base (AI Wikipedia corpus)
├── chatbot.py          # Main chatbot logic and CLI interface
├── preprocessor.py     # Text preprocessing pipeline
├── requirements.txt    # Project dependencies
└── README.md           # Project documentation

## ⚙️ Setup Instructions

### 1. Clone the repository
```bash
git clone https://github.com/yourusername/nlp-chatbot.git
cd nlp-chatbot
```

### 2. Create and activate virtual environment
```bash
python -m venv chatbot_env
chatbot_env\Scripts\activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Download NLTK data
```python
import nltk
nltk.download('punkt_tab')
nltk.download('wordnet')
nltk.download('stopwords')
nltk.download('punkt')
```

### 5. Download spaCy model
```bash
python -m spacy download en_core_web_sm
```

### 6. Run the chatbot
```bash
python chatbot.py
```

---

## 💬 Sample Conversation
==================================================
Welcome to the AI Chatbot!
Type 'quit' or 'bye' to exit.
You: hello
Bot: Hey there!
You: what is machine learning?
Bot: Machine learning is a method of data analysis that automates
analytical model building.
You: thanks
Bot: You're welcome! Feel free to ask more questions.
You: bye
Bot: Goodbye! It was nice chatting with you.

---

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python 3.11 | Core language |
| NLTK | Tokenization and Lemmatization |
| spaCy | NLP pipeline |
| scikit-learn | TF-IDF Vectorization and Cosine Similarity |
| NumPy | Numerical operations |

---

## ⚠️ Limitations

- Responses are limited to content in the corpus
- TF-IDF lacks semantic understanding — similar queries may return different answers
- No conversation memory or context tracking

---

## 🚀 Future Improvements

- Upgrade to transformer-based embeddings (Hugging Face `sentence-transformers`)
- Add a Flask web interface
- Expand corpus to multiple domains
- Add conversation memory

---

## 👤 Author

**Harsh Srivastava**  
[GitHub](https://github.com/HarshSrivastava10)