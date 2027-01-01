import os
import re
import joblib
from django.conf import settings
from django.shortcuts import render, redirect
from .models import SentimentHistory

MODEL_PATH = os.path.join(settings.BASE_DIR, "sentiment_model.joblib")
VECTORIZER_PATH = os.path.join(settings.BASE_DIR, "tfidf_vectorizer.joblib")

model = joblib.load(MODEL_PATH)
vectorizer = joblib.load(VECTORIZER_PATH)

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+|https\S+", "", text, flags=re.MULTILINE)
    text = re.sub(r"@\w+|#", "", text)
    text = re.sub(r"<.*?>", "", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def index(request):
    result = None
    error_msg = None

    if request.method == "POST":
        if "clear_history" in request.POST:
            SentimentHistory.objects.all().delete()
            return redirect("index")

        user_text = request.POST.get("user_text", "").strip()
        if not user_text:
            error_msg = "Please enter some text to analyze."
        else:
            cleaned = clean_text(user_text)
            if not cleaned:
                error_msg = "Please enter valid alphabetic words."
            else:
                features = vectorizer.transform([cleaned])
                pred_label = model.predict(features)[0].capitalize()
                probs = model.predict_proba(features)[0]
                classes = list(model.classes_)

                prob_dict = {
                    cls: round(float(prob) * 100, 2)
                    for cls, prob in zip(classes, probs)
                }

                record = SentimentHistory.objects.create(
                    user_text=user_text,
                    predicted_sentiment=pred_label,
                    positive_prob=prob_dict.get("positive", 0.0),
                    neutral_prob=prob_dict.get("neutral", 0.0),
                    negative_prob=prob_dict.get("negative", 0.0),
                )
                result = record

    history = SentimentHistory.objects.all()[:15]
    return render(
        request,
        "analyzer/index.html",
        {"result": result, "history": history, "error_msg": error_msg},
    )