import nltk
import string
from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Initialize the lemmatizer
lemmatizer = WordNetLemmatizer()

def load_corpus(filepath):  # Opens the data.txt and returns it as a single string.
    """Read the corpus from a file and return raw text."""
    with open(filepath, "r", encoding="utf-8") as f: # Handles special characters in the text.
        return f.read()
    
def get_sentences(text):
    """Split raw text into sentences."""
    return sent_tokenize(text) # Splits that string into a Python list of sentences.

def preprocess_text(text):
    """Lowercase, tokenize, remove punctuation, stop words, and then lemmatize."""
    # Step 1 - Lowercase
    text = text.lower()

    # Step 2 - Word Tokenization
    tokens = word_tokenize(text)

    # Step 3 - Remove Punctuation and Stop Words
    stop_words = set(stopwords.words('english'))
    tokens = [t for t in tokens if t not in string.punctuation and t not in stop_words]

    # Step 4 - Lemmatization
    tokens = [lemmatizer.lemmatize(t) for t in tokens]

    return tokens