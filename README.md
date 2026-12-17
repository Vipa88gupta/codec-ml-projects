# Spam Email Classifier
Detects spam emails using TF-IDF features, comparing Naive Bayes and Linear SVM.

**Data:** [Enron-Spam](https://github.com/MWiechmann/enron_spam_data), duplicates removed.

**Run:** `pip install -r requirements.txt` then `python spam_classifier.py`

| Model (20% test set) | Accuracy |
|---|---|
| Naive Bayes | 98.6% |
| Linear SVM | 99.1% |

**Limitation:** trained on older corporate email, so accuracy on today's spam will likely be lower.

![Confusion matrix](confusion_matrix.png)
