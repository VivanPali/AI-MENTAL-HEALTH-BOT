from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

texts = [
    "i feel very sad and lonely",
    "i am depressed and stressed",
    "i feel anxious all the time",
    "nothing makes me happy",
    "i feel hopeless and tired",
    "i am worried about my future",
    "i feel calm and relaxed",
    "i am happy today",
    "life is going well",
    "i feel motivated and confident"
]

labels = [
    "DISTRESS", "DISTRESS", "ANXIETY",
    "DISTRESS", "DISTRESS", "ANXIETY",
    "CALM", "HAPPY", "HAPPY", "HAPPY"
]

vectorizer = TfidfVectorizer(
    stop_words="english",
    lowercase=True  
)

X = vectorizer.fit_transform(texts)

model = LogisticRegression()
model.fit(X, labels)

crisis_keywords = [
    "suicide", "kill myself", "end my life",
    "die", "self harm", "hurt myself"
]

print("\nAI Mental Health Companion Bot")
print("I'm here to listen and support you.")
print("Type 'exit' to end the conversation.\n")

while True:
    user_input = input("You: ").strip().lower()  

    if user_input == "exit":
        print("Bot: Take care. You are not alone.")
        break

    if any(keyword in user_input for keyword in crisis_keywords):
        print("\nBot: I'm really sorry you're feeling this much pain.")
        print("Bot: You deserve help and support.")
        print("Bot: Please reach out to a trusted person or a mental health professional.")
        print("Bot: If you are in immediate danger, contact local emergency services.\n")
        continue

    user_vector = vectorizer.transform([user_input])
    emotion = model.predict(user_vector)[0]

    if emotion == "DISTRESS":
        print("\nBot: I'm really sorry you're feeling this way.")
        print("Bot: It's okay to feel overwhelmed sometimes.")
        print("Bot: Try talking to someone you trust.\n")

    elif emotion == "ANXIETY":
        print("\nBot: It sounds like you're feeling anxious.")
        print("Bot: Try slow breathing or grounding exercises.")
        print("Bot: You're doing your best.\n")

    elif emotion == "CALM":
        print("\nBot: I'm glad you're feeling calm.")
        print("Bot: Keep taking care of yourself.\n")

    elif emotion == "HAPPY":
        print("\nBot: That's great to hear!")
        print("Bot: Hold on to these positive moments.\n")

    else:
        print("\nBot: Thank you for sharing. I'm here to listen.\n")
