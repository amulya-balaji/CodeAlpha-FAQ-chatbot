import pandas as pd
import re
from datetime import datetime
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load dataset
data = pd.read_csv("faq_data.csv")

questions = data["question"].tolist()
answers = data["answer"].tolist()

# NLP setup
stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()

# Text preprocessing
def preprocess(text):

    text = text.lower()

    text = re.sub(r'[^a-zA-Z\s]', '', text)

    tokens = word_tokenize(text)

    tokens = [
        lemmatizer.lemmatize(word)
        for word in tokens
        if word not in stop_words
    ]

    return " ".join(tokens)

# Process FAQ questions
processed_questions = [
    preprocess(question)
    for question in questions
]

# TF-IDF Vectorization
vectorizer = TfidfVectorizer()

faq_vectors = vectorizer.fit_transform(
    processed_questions
)

# Chatbot response function
def chatbot_response(user_input):

    processed_input = preprocess(user_input)

    user_vector = vectorizer.transform([processed_input])

    similarity_scores = cosine_similarity(
        user_vector,
        faq_vectors
    )

    best_match_index = similarity_scores.argmax()

    confidence = similarity_scores[0][best_match_index]

    if confidence < 0.25:
        return (
            "Sorry, I couldn't find a relevant answer.",
            confidence
        )

    return (
        answers[best_match_index],
        confidence
    )

# Chat loop
chat_history = []
print("\n" + "="*50)
print("      FAQ CHATBOT - CODEALPHA PROJECT")
print("="*50)

print("\nCommands:")
print("help  -> show available FAQs")
print("history -> show chat history")
print("exit -> quit chatbot")

print("\nBot: Hello! Ask me any question.\n")

while True:

    user_input = input("You: ")

    if user_input.lower() == "exit":

        print("\nBot: Thank you for using FAQ Chatbot.")
        break

    elif user_input.lower() == "help":

        print("\nAvailable FAQ Questions:\n")

        for i, q in enumerate(questions, start=1):

            print(f"{i}. {q}")

        print()

        continue

    elif user_input.lower() == "history":

        print("\nConversation History:\n")

        if not chat_history:

            print("No conversation yet.\n")

        else:

            for item in chat_history:

                print(item)

            print()

        continue

    response, confidence = chatbot_response(
        user_input
    )

    timestamp = datetime.now().strftime(
        "%H:%M:%S"
    )

    print(
        f"Bot: {response}"
    )

    print(
        f"(Confidence Score: {confidence:.2f})\n"
    )

    history_entry = (
    f"[{timestamp}] You: {user_input} | Bot: {response}"
    )

# Save conversation to file
    with open("chat_log.txt", "a", encoding="utf-8") as file:
        file.write(history_entry + "\n")

# Save conversation in memory
    chat_history.append(
        history_entry
    )