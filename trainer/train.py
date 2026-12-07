import json
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

# 1. load data
df = pd.read_csv("/data/spam.csv")
X_train, X_test, y_train, y_test = train_test_split(
    df["text"], df["label"], test_size=0.2, random_state=42, stratify=df["label"])

# 2. train: text -> TF-IDF word scores -> logistic regression
model = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2),
                      LogisticRegression(max_iter=1000, class_weight="balanced"))
model.fit(X_train, y_train)

# 3. test on data the model has never seen
pred = model.predict(X_test)
metrics = {"accuracy": accuracy_score(y_test, pred), "f1_spam": f1_score(y_test, pred)}
print(metrics)

# 4. save model + scores
joblib.dump(model, "/models/model.pkl")
json.dump(metrics, open("/models/metrics.json", "w"))