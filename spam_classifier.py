"""Spam email classifier: TF-IDF + Naive Bayes / Linear SVM on the Enron-Spam dataset."""
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

URL = "https://raw.githubusercontent.com/MWiechmann/enron_spam_data/master/enron_spam_data.zip"

df = pd.read_csv(URL)
df["text"] = df["Subject"].fillna("") + " " + df["Message"].fillna("")
df = df.drop_duplicates("text")  # avoid the same email in train and test
X_train, X_test, y_train, y_test = train_test_split(
    df["text"], df["Spam/Ham"], test_size=0.2, stratify=df["Spam/Ham"], random_state=42)

results = {}
for name, clf in [("Naive Bayes", MultinomialNB()), ("Linear SVM", LinearSVC())]:
    model = make_pipeline(TfidfVectorizer(stop_words="english", min_df=2), clf)
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    results[name] = (f1_score(y_test, pred, pos_label="spam"), model, pred)
    print(f"\n{name}\n{classification_report(y_test, pred, digits=3)}")

best = max(results, key=lambda k: results[k][0])
_, model, pred = results[best]
print("Best model:", best)
ConfusionMatrixDisplay.from_predictions(y_test, pred)
plt.title(best)
plt.savefig("confusion_matrix.png", dpi=120)

for msg in ["Congratulations! You won a free prize. Click here to claim your money now",
            "Hi team, please find attached the meeting notes for Monday"]:
    print(f"{model.predict([msg])[0]:4} <- {msg}")
