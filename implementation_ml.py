import joblib

# load the model and the vectorizer
EmotionAI = joblib.load("emotionAI_rf.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")

sentence = ["I am happy"]

X = vectorizer.transform(sentence).toarray()

prediction = EmotionAI.predict(X)

print("Prediction:", "happy" if prediction[0] == 1 else "sad")
