import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


df = pd.read_csv("data/dataset.csv")

X = df["text"]
y = df["label"]


model = Pipeline([
    ("tfidf", TfidfVectorizer()),
    ("classifier", LogisticRegression())
])

model.fit(X, y)


while True:

    text = input("\nEnter a study question: ")

    if text.lower() == "exit":
        break

    prediction = model.predict([text])[0]

    probabilities = model.predict_proba([text])[0]

    confidence = max(probabilities)

    print("Prediction:", prediction)
    print("Confidence:", round(confidence * 100, 2), "%")