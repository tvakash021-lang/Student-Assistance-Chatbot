from pymongo import MongoClient
import json

# Connect to MongoDB
client = MongoClient("mongodb://localhost:27017/")
db = client["studentChatbotDB"]  # Your database
collection = db["intents"]       # Your collection

# Load the JSON file
with open("intents_unit1.json", "r") as file:
    data = json.load(file)

# Optional: clear old data
collection.delete_many({})

# Insert the new intents
collection.insert_one(data)
print("✅ Intents inserted successfully into MongoDB!")
