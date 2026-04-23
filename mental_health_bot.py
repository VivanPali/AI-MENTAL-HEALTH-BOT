from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import random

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
    "i feel motivated and confident",
    "i am very angry right now",
    "i feel frustrated and mad"
]

labels = [
    "DISTRESS", "DISTRESS", "ANXIETY",
    "DISTRESS", "DISTRESS", "ANXIETY",
    "CALM", "HAPPY", "HAPPY", "HAPPY",
    "ANGRY", "ANGRY"
]

vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
X = vectorizer.fit_transform(texts)

model = LogisticRegression(max_iter=200)
model.fit(X, labels)


crisis_keywords = [
    "suicide", "kill myself", "end my life",
    "die", "self harm", "hurt myself"
]

responses = {
    "DISTRESS": [
        ("I'm really sorry you're feeling this way.",
         "Try talking to someone you trust or writing your thoughts."),
        ("That sounds tough.",
         "Take small steps and don't pressure yourself too much.")
    ],
    "ANXIETY": [
        ("It sounds like you're feeling anxious.",
         "Try deep breathing: inhale slowly and exhale gently."),
        ("You're doing your best.",
         "Focus on one small task at a time.")
    ],
    "HAPPY": [
        ("That's great to hear! 😊",
         "Keep doing what makes you happy."),
        ("I'm glad you're feeling good!",
         "Enjoy this moment and share positivity.")
    ],
    "CALM": [
        ("That's a peaceful state to be in.",
         "Maintain it with relaxing activities."),
        ("Glad you're feeling relaxed.",
         "Keep taking care of yourself.")
    ],
    "ANGRY": [
        ("I understand you're feeling angry.",
         "Take a pause and breathe before reacting."),
        ("It's okay to feel angry.",
         "Try a short walk or calming music.")
    ]
}

print("\n🤖 AI Mental Health Companion Bot")
print("I'm here to listen and support you.")
print("Type 'exit' to end the conversation.\n")


while True:
    user_input = input("You: ").strip().lower()

    if user_input == "exit":
        print("Bot: Take care. You are not alone ❤️")
        break

    greetings = ["hi", "hello", "hey", "hii", "good morning", "good evening", "what's up"]
    if any(greet in user_input for greet in greetings):
        print("\nBot: Hey there! 😊")
        print("Bot: How are you feeling today?\n")
        continue


    small_talk = ["how are you", "how r u", "are you okay"]
    if any(talk in user_input for talk in small_talk):
        print("\nBot: I'm here and ready to listen 😊")
        print("Bot: Tell me how you're feeling.\n")
        continue


    if any(keyword in user_input for keyword in crisis_keywords):
        print("\nBot: I'm really sorry you're feeling this much pain.")
        print("Bot: Please reach out to a trusted person or a professional.")
        print("Bot: If in danger, contact emergency services.\n")
        continue


    happy_words = ["happy", "great", "awesome", "good", "amazing"]
    distress_words = ["sad", "depressed", "lonely", "tired", "hopeless"]
    anxiety_words = ["anxious", "worried", "stress", "nervous"]
    calm_words = ["calm", "relaxed", "peaceful"]
    angry_words = ["angry", "mad", "frustrated", "annoyed"]

    scores = {
        "HAPPY": sum(word in user_input for word in happy_words),
        "DISTRESS": sum(word in user_input for word in distress_words),
        "ANXIETY": sum(word in user_input for word in anxiety_words),
        "CALM": sum(word in user_input for word in calm_words),
        "ANGRY": sum(word in user_input for word in angry_words)
    }

    emotion = max(scores, key=scores.get)

    if scores[emotion] == 0:
        user_vector = vectorizer.transform([user_input])
        probs = model.predict_proba(user_vector)[0]
        confidence = max(probs)

        if confidence < 0.4:
            emotion = "UNKNOWN"
        else:
            emotion = model.predict(user_vector)[0]

    if emotion == "UNKNOWN":
        print("\nBot: I may not fully understand, but I'm here for you.")
        print("Bot: Could you tell me more about how you're feeling?\n")

    else:
        message, solution = random.choice(responses.get(emotion, [("I'm here to listen.", "")]))

        print(f"\nBot: {message}")
        print(f"Suggestion: {solution}")
        print(f"(Detected Emotion: {emotion})\n")
