
from sklearn.svm import SVC
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import numpy as np

# 1. Load data
wine = load_wine()
X = wine.data
y = wine.target

# 2. Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# 3. Models
svc = Pipeline ([("scaler", StandardScaler()), ("model", SVC())])

log_reg = Pipeline([("scaler", StandardScaler()), ("model", LogisticRegression(max_iter=1000))])

rf = RandomForestClassifier(random_state=42)

models = {"SVC": svc, "logistic Regression": log_reg, "Random Forest": rf}

# 4. Train and evaluate
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    print(f"\n===== {name} =====")
    print("Accuracy:", round(accuracy_score(y_test, y_pred), 4))
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    print("Classification Report:")
    print(classification_report(y_test, y_pred, target_names=wine.target_names))

print("\n===== CROSS-VALIDATION =====")
for name, model in models.items():
    scores = cross_val_score(model, X, y, cv=5, scoring="accuracy")
    print(f"\n{name}")
    print("CV scores:", scores)
    print("Mean CV accuracy:", round(np.mean(scores), 4))
    print("Std:", round(np.std(scores), 4))	
# WNIOSEK: On the single test split, Random Forest achieved the highest accuracy (1.00).
# However, 5-fold cross-validation showed that SVC and Logistic Regression performed slightly better on average than Random Forest.
# This suggests that SVC and Logistic Regression generalized more consistently across different folds, while Random Forest likely benefited from a favorable single train/test split.
