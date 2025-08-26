from sentence_transformers import SentenceTransformer
import joblib
import numpy as np

# Load the sentence transformer model and the classifier
transformer_model = SentenceTransformer('all-MiniLM-L6-v2')
# Load the saved classification model
classifier = joblib.load('models/log_classifier.joblib')

def classify_with_bert(log_message): 

    # Compute embedding for log message
    message_embedding = transformer_model.encode([log_message])

    probabilities = classifier.predict_proba(message_embedding)[0]
    if max(probabilities) < 0.5:
        return "Unclassified"
    
    # Predict the class using the loaded classifier
    prediction = classifier.predict(message_embedding)[0]

    # Retuen the predicted class
    return prediction

if __name__ == '__main__':
    logs = [
        "alpha.osapi_compute.wsgi.server - 12.10.11.1 - API returned 404 not found error",
        "GET /v2/3454/servers/detail HTTP/1.1 RCODE   404 len: 1583 time: 0.1878400",
        "System crashed due to drivers errors when restarting the server",
        "Hey bro, chill ya!",
        "Multiple login failures occurred on user 6454 account",
        "Server A790 was restarted unexpectedly during the process of data transfer"
    ]

    for log in logs:
        label = classify_with_bert(log)
        print(log, "->", label)