import tkinter as tk
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Initialize tools
stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

# Sample FAQ data
faq_data = {
    "What is your return policy?": "You can return any product within 30 days of purchase.",
    "How long does shipping take?": "Shipping usually takes 5-7 business days.",
    "Do you offer international shipping?": "Yes, we ship to most countries worldwide.",
    "How can I track my order?": "You can track your order using the tracking link sent to your email.",
    "What payment methods are accepted?": "We accept credit cards, PayPal, and Apple Pay."
}

faq_questions = list(faq_data.keys())
faq_answers = list(faq_data.values())

def preprocess(text):
    tokens = word_tokenize(text.lower())
    filtered_tokens = [lemmatizer.lemmatize(word) for word in tokens if word.isalpha() and word not in stop_words]
    return " ".join(filtered_tokens)

preprocessed_questions = [preprocess(q) for q in faq_questions]

vectorizer = TfidfVectorizer()
tfidf_matrix = vectorizer.fit_transform(preprocessed_questions)

def get_answer(user_question):
    user_clean = preprocess(user_question)
    user_vec = vectorizer.transform([user_clean])
    similarity = cosine_similarity(user_vec, tfidf_matrix)
    max_index = similarity.argmax()
    max_score = similarity[0, max_index]
    
    if max_score > 0.3:
        return faq_answers[max_index]
    else:
        return "Sorry, I couldn't find a matching answer."

# GUI
def ask_question():
    user_input = entry.get()
    if user_input.strip() == "":
        return
    answer = get_answer(user_input)
    chat_log.insert(tk.END, "You: " + user_input + "\n")
    chat_log.insert(tk.END, "Bot: " + answer + "\n\n")
    entry.delete(0, tk.END)

root = tk.Tk()
root.title("FAQ Chatbot (with NLTK)")

chat_log = tk.Text(root, height=20, width=60)
chat_log.pack(pady=10)

entry = tk.Entry(root, width=50)
entry.pack(side=tk.LEFT, padx=10)

ask_button = tk.Button(root, text="Ask", command=ask_question)
ask_button.pack(side=tk.LEFT)

root.mainloop()
