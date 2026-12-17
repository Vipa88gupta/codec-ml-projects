# Machine Learning Internship Projects

Two projects completed for the Codec Technologies internship.

## 1. Spam Email Classifier
Detects spam emails using TF-IDF features, comparing Naive Bayes and Linear SVM.

**Data:** [Enron-Spam](https://github.com/MWiechmann/enron_spam_data), duplicates removed

| Model (20% test set) | Accuracy |
|---|---|
| Naive Bayes | 98.6% |
| Linear SVM | 99.1% |

**Limitation:** the emails are old corporate mail, so accuracy on today's spam will likely be lower.

![Confusion matrix](spam-email-classifier/confusion_matrix.png)

## 2. Customer Churn Prediction
Predicts which telecom customers are likely to leave, comparing Logistic Regression and Random Forest with 5-fold cross-validation.

**Data:** [IBM Telco Customer Churn](https://github.com/IBM/telco-customer-churn-on-icp4d)

**Results (Random Forest, test set):** ROC-AUC 0.84, churn recall 77%, churn precision 53%

**Key factors:** tenure, contract type, charges, online security and tech support

![Key factors](customer-churn-prediction/key_factors.png)

## How to run
```bash
cd spam-email-classifier        # or customer-churn-prediction
pip install -r requirements.txt
python spam_classifier.py       # or churn_prediction.py
```
