"""Customer churn prediction on the IBM Telco dataset."""
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.compose import make_column_transformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

URL = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"

df = pd.read_csv(URL).drop(columns="customerID")
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)  # blanks = new customers
X, y = df.drop(columns="Churn"), (df["Churn"] == "Yes").astype(int)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

num = X.select_dtypes("number").columns
cat = X.columns.difference(num)
prep = make_column_transformer((StandardScaler(), num), (OneHotEncoder(handle_unknown="ignore"), cat))

models = {
    "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
    "Random Forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=5,
                                            class_weight="balanced", random_state=42),
}
pipes = {n: make_pipeline(prep, m) for n, m in models.items()}
cv = {n: cross_val_score(p, X_train, y_train, cv=5, scoring="roc_auc").mean() for n, p in pipes.items()}
print("Cross-validation ROC-AUC:", {n: round(float(s), 3) for n, s in cv.items()})

best = max(cv, key=cv.get)
model = pipes[best].fit(X_train, y_train)
print("Best model:", best)
print("Test ROC-AUC:", round(roc_auc_score(y_test, model.predict_proba(X_test)[:, 1]), 3))
print(classification_report(y_test, model.predict(X_test), target_names=["Stays", "Churns"]))

# Key factors: coefficients (logistic) or importances (forest)
names = [n.split("__")[1] for n in model[0].get_feature_names_out()]
est = model[-1]
values = est.coef_[0] if hasattr(est, "coef_") else est.feature_importances_
s = pd.Series(values, index=names)
top = s.loc[s.abs().sort_values(ascending=False).index[:10]][::-1]
print("\nTop factors:\n", top[::-1].round(3))
top.plot.barh(title="Top churn factors")
plt.tight_layout()
plt.savefig("key_factors.png", dpi=120)
