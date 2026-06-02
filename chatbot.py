import warnings
warnings.filterwarnings("ignore")

import string
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from preprocessor import load_corpus, get_sentences, preprocess_text
import random

# --- Load and prepare the corpus ---
text = load_corpus("corpus/data.txt")  # Load the cleaned corpus
sentences = get_sentences(text)  # Split into sentences

# --- Rule-based responses ---
greetings_input = ["hi", "hello", "hey", "greetings", "whats up", "sup", "howdy", "good morning", "good afternoon", "good evening"]
greetings_response = ["Hey there!", "Hi! Ask me anything about Artificial Intelligence.", "Hello! How can I assist you?", "Greetings! What would you like to know about AI?"]

farewell_input = ["bye", "goodbye", "see you", "farewell", "exit", "quit"]
farewell_response = ["Goodbye!", "See you later!", "Farewell! Have a great day!", "Bye! Come back if you have more questions about AI."]

thanks_input = ["thanks", "thank you", "thx", "appreciate it", "great", "good", "nice", "awesome", "helpful", "informative", "useful", "excellent", "fantastic", "wonderful", "amazing", "perfect", "brilliant", "superb", "outstanding", "terrific", "fabulous", "marvelous", "incredible", "phenomenal"]
thanks_response = ["You're welcome!", "No problem!", "Glad I could help!", "Anytime! Feel free to ask more about AI."]

def handle_rules(user_input):
    """Check if the user input matches any of the predefined rules and return an appropriate response."""

    text = user_input.lower().strip()

    # Check for greetings
    if any(greet in text for greet in greetings_input):
        return random.choice(greetings_response)  # You can randomize this if you want

    # Check for farewells
    if any(farewell in text for farewell in farewell_input):
        return random.choice(farewell_response)  # You can randomize this if you want

    # Check for thanks
    if any(thank in text for thank in thanks_input):
        return random.choice(thanks_response)  # You can randomize this if you want

    return None  # No rule matched

def chat(user_input):
    """Master function — checks rules first, then falls back to retrieval."""

    # First, check if the input matches any of the predefined rules
    rule_response = handle_rules(user_input)
    if rule_response:
        return rule_response
    
    

    # If no rules matched, proceed with the retrieval-based response
    return get_response(user_input)

def get_response(user_input):
    """Find the most similar sentence in the corpus to the user input and return it as a response."""

    # Add user input temporalily to the sentences list for vectorization
    sentences.append(user_input)

    # Vectorize all sentences using TF-IDF
    vectorizer = TfidfVectorizer(tokenizer=preprocess_text) # Converts all sentences into a TF-IDF matrix, which is a numerical representation of the text data. Each row corresponds to a sentence, and each column corresponds to a unique word in the corpus. The values in the matrix represent the importance of each word in each sentence, based on how frequently it appears in that sentence and how common it is across all sentences.

    tfidf_matrix = vectorizer.fit_transform(sentences)

    # Compute cosine similarity of user input vs all sentences
    similarity_scores = cosine_similarity(tfidf_matrix[-1], tfidf_matrix[:-1])

    # Remove user input from sentence list (keep corpus clean)
    sentences.pop()

    # Get the best score and its index
    best_score = similarity_scores.max() # max() returns the highest similarity score from the similarity_scores array, which indicates how closely the user input matches the most similar sentence in the corpus.
    best_match_index = similarity_scores.argmax() # argmax() returns the index of the maximum value in the similarity_scores array, which corresponds to the sentence in the corpus that is most similar to the user input.

    # Apply threshold to determine if we have a good match
    if best_score < 0.20:
        return "I'm sorry, I don't have enough information on that topic. Try asking something about Artificial Intelligence."

    if best_match_index + 1 < len(sentences):
        return sentences[best_match_index] + " " + sentences[best_match_index + 1]
    return sentences[best_match_index]

if __name__ == "__main__":
    print("="*50)
    print("Welcome to the AI Chatbot! Ask me anything about Artificial Intelligence.")
    print("Type 'exit' or 'quit' to end the conversation.")
    print("="*50)
    print()

    while True:
        try:
            user_input = input("You:").strip()

            #Skip empty inputs
            if not user_input:
                continue
            
            # Get response
            response = chat(user_input)
            print(f"Bot: {response}")
            print()

            # Exit condition
            if any(word in user_input.lower() for word in farewell_input):
                break
        
        except KeyboardInterrupt:
            print("\nBot: Goodbye! Have a great day!")
            break