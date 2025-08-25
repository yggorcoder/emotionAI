from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib

frases = [
        
    "The sun is shining and the world seems like an amazing place today.",
    "There is always something to smile about, even on the most difficult days.",
    "Life is a wonderful adventure, full of good surprises.",
    "Celebrate the small victories, they make the journey sweeter.",
    "Happiness is contagious, spread it wherever you go.",
    "I found my place in the world and the peace I was always looking for.",
    "Each new day is an opportunity to be the best version of yourself.",
    "Gratitude is the key to opening the doors of joy.",
    "Laughter is the best medicine, and today I am well-medicated.",
    "Embrace life with passion and it will embrace you back with joy.",
    "The darkness of the night seems to last longer than the day.",
    "I feel an emptiness in my chest that saudade cannot fill.",
    "Some pains are so deep that words cannot describe them.",
    "The rain outside reflects the storm I feel within.",
    "The joy of others only makes me feel more alone.",
    "Memories are like ghosts that haunt the present.",
    "The silence of this house is the loudest sound I've ever heard.",
    "No matter how hard I try, it seems the world doesn't understand me.",
    "Hope is a luxury I can no longer afford.",
    "The weight of the world on my shoulders prevents me from moving forward.",
    "The melody of life is in harmony and I feel complete.",
    "The world is full of opportunities and every day I discover a new reason to smile.",
    "The lightness of the soul is a gift I celebrate at every moment.",
    "I found inner peace and everything around me seems to reflect that tranquility.",
    "Happiness is a daily choice, and today I chose to be happy.",
    "The present is a gift, and today I am living every moment intensely.",
    "The magic of life resides in the small details, and today I noticed all of them.",
    "Gratitude is the secret to lasting joy, and I am grateful for everything.",
    "Celebrate the achievements, no matter how small, because they build victory.",
    "The light at the end of the tunnel is actually the joy I carry with me.",
    "Loneliness is an unwanted visitor that consumes me from within.",
    "The emptiness of the soul echoes in my chest, and sadness is the only answer.",
    "The night seems endless, and the darkness reflects my own soul.",
    "Memories are like thorns that pierce me every time I look back.",
    "Hope is an illusion that makes me suffer, so I prefer to have none.",
    "The world moves on, and I feel stuck in time.",
    "Pain is a constant companion, and relief seems like a distant dream.",
    "Words get lost in my throat, because I can't express the pain I feel.",
    "The weight of the silence is the only thing that keeps me company right now.",
    "The rain outside is the only thing that cries with me."
]

# alegria =1, tristeza = 0
Y = [1,1,1,1,1,1,1,1,1,1,0,0,0,0,0,0,0,0,0,0,1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]

# Criar o vetor: vetorizar

vectorizer = TfidfVectorizer(ngram_range=(1,2), stop_words='english')
X = vectorizer.fit_transform(frases).toarray()

# print("Palavras únicas:", vectorizer.get_feature_names_out())
# print(X)

# Divide the data
x_train, x_test, y_train, y_test = train_test_split(X, Y, test_size=0.30, random_state=42)

# Create model
EmotionAI = RandomForestClassifier(n_estimators=100, random_state=42)
# Train model
EmotionAI.fit(x_train,y_train)

# Make predictions
y_pred_rf = EmotionAI.predict(x_test)

# Check accuracy
accuracy = accuracy_score(y_test, y_pred_rf)

print(y_test, y_pred_rf)
print("Acurácia do modelo:", accuracy)

# Save model
joblib.dump(EmotionAI, "emotionAI_rf.pkl")
joblib.dump(vectorizer, "tfidf_vectorizer.pkl")

print("Model Saved!")