from flask import Flask, render_template, request
import random
import pickle
import numpy as np
import tensorflow as tf
from pymongo import MongoClient
from nltk.stem import WordNetLemmatizer
from datetime import datetime
import nltk
nltk.download('wordnet')

app = Flask(__name__)

# MongoDB connection
client = MongoClient("mongodb://localhost:27017/")  # Adjust if needed
db = client["studentChatbotDB"]  # Your DB name
collection = db["intents"]  # Your collection name

# Initialize lemmatizer and other variables
lemmatizer = WordNetLemmatizer()
words = []
classes = []
documents = []
ignore_letters = ['?', '!', '.', ',']

# Fetch intents from MongoDB
intents_document = collection.find_one()
intents = intents_document["intents"]

# Process intents to prepare training data
for intent in intents:
    for pattern in intent['patterns']:
        word_list = pattern.lower().split()
        words.extend(word_list)
        documents.append((word_list, intent['tag']))
        if intent['tag'] not in classes:
            classes.append(intent['tag'])

# Lemmatize words and clean them
words = [lemmatizer.lemmatize(w) for w in words if w not in ignore_letters]
words = sorted(set(words))
classes = sorted(set(classes))

# Save words and classes for future use
pickle.dump(words, open('words.pkl', 'wb'))
pickle.dump(classes, open('classes.pkl', 'wb'))

# Create training data
training_sentences = []
training_labels = []

output_empty = [0] * len(classes)

for doc in documents:
    bag = []
    pattern_words = [lemmatizer.lemmatize(w.lower()) for w in doc[0]]
    for w in words:
        bag.append(1 if w in pattern_words else 0)
    
    output_row = list(output_empty)
    output_row[classes.index(doc[1])] = 1

    training_sentences.append(bag)
    training_labels.append(output_row)

# Shuffle and convert to numpy arrays
training_sentences = np.array(training_sentences)
training_labels = np.array(training_labels)

# Build and train the model
model = tf.keras.Sequential([
    tf.keras.layers.Dense(128, input_shape=(len(training_sentences[0]),), activation='relu'),
    tf.keras.layers.Dropout(0.5),
    tf.keras.layers.Dense(64, activation='relu'),
    tf.keras.layers.Dropout(0.5),
    tf.keras.layers.Dense(len(training_labels[0]), activation='softmax')
])

sgd = tf.keras.optimizers.SGD(learning_rate=0.01, momentum=0.9, nesterov=True)
model.compile(loss='categorical_crossentropy', optimizer=sgd, metrics=['accuracy'])
model.fit(training_sentences, training_labels, epochs=200, batch_size=5, verbose=1)

# Save the trained model
model.save('chatbot_model.h5')

print("Model training complete and saved.")

# Load the trained model
model = tf.keras.models.load_model('chatbot_model.h5')

# Function to clean up user input
def clean_up_sentence(sentence):
    sentence_words = sentence.lower().split()
    sentence_words = [lemmatizer.lemmatize(w) for w in sentence_words]
    return sentence_words

# Function to convert sentence to bag of words
def bag_of_words(sentence, words):
    sentence_words = clean_up_sentence(sentence)
    bag = [0] * len(words)
    for w in sentence_words:
        for i, word in enumerate(words):
            if word == w:
                bag[i] = 1
    return np.array(bag)

# Function to predict class of the sentence
def predict_class(sentence):
    bow = bag_of_words(sentence, words)
    result = model.predict(np.array([bow]))[0]
    threshold = 0.25
    results = [[i, r] for i, r in enumerate(result) if r > threshold]
    results.sort(key=lambda x: x[1], reverse=True)
    return_list = []
    for r in results:
        return_list.append({'intent': classes[r[0]], 'probability': str(r[1])})
    return return_list

# Function to get a response from the intents
def get_response(intents_list, intents_json):
    if intents_list:
        tag = intents_list[0]['intent']
        # Iterate over the list of intents directly (since intents_json is a list)
        for intent in intents_json:  # Change this line to iterate directly over the list
            if intent['tag'] == tag:
                return random.choice(intent['responses'])
    return "I didn't understand that. Can you try again?"


# Flask route to handle user requests
@app.route("/")
def home():
    return render_template("index.html")

@app.route("/get", methods=["POST"])
def chatbot_response():
    user_message = request.form['msg']
    intents_list = predict_class(user_message)
    bot_response = get_response(intents_list, intents)

    # Save to MongoDB
    conversation_entry = {
        "user_message": user_message,
        "bot_response": bot_response,
        "intent": intents_list[0]['intent'] if intents_list else "unknown",
        "confidence": intents_list[0]['probability'] if intents_list else "0",
        "timestamp": tf.timestamp().numpy().item()  # or use datetime.utcnow() from Python
    }

    db["conversations"].insert_one(conversation_entry)

    return bot_response


if __name__ == "__main__":
    app.run(debug=True)


