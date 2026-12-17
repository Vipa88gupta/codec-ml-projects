# Customer Churn Prediction
Predicts which telecom customers are likely to leave.

**Data:** [IBM Telco Customer Churn](https://github.com/IBM/telco-customer-churn-on-icp4d)

**Run:** `pip install -r requirements.txt` then `python churn_prediction.py`

**Method:** Logistic Regression and Random Forest compared with 5-fold cross-validation, with balanced class weights.

**Results (Random Forest, test set):** ROC-AUC 0.84, churn recall 77%, churn precision 53%.

**Key factors:** short tenure, month-to-month contracts, charges, and lack of online security or tech support.

![Key factors](key_factors.png)
