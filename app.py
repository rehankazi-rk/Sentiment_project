from flask import Flask, request, render_template
import joblib

app = Flask(__name__)

# Load model and vectorizer
model = joblib.load("sentiment_model.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")

@app.route("/", methods=["GET", "POST"])
def home():
    result = ""  # define result upfront to avoid UnboundLocalError

    if request.method == "POST":
        user_input = request.form.get("text", "")  # safer with get()
        if user_input.strip():  # make sure input is not empty
            user_vec = vectorizer.transform([user_input])
            
            # Predict sentiment
            prediction = model.predict(user_vec)
            
            # Get probability (confidence)
            if hasattr(model, "predict_proba"):
                probs = model.predict_proba(user_vec)
                confidence = max(probs[0]) * 100
                result = f"{prediction[0]} ({confidence:.1f}%)"
            else:
                result = prediction[0]  # for models like MultinomialNB

    return render_template("index.html", result=result)

import os

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))