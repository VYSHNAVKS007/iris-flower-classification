import joblib
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

print("--- Re-generating perfect pipeline files ---")

# 1. Load data
iris = load_iris()

# 2. Correctly set up and fit the Scaler
actual_scaler = StandardScaler()
X_scaled = actual_scaler.fit_transform(iris.data)
print(f"Verified Scaler Type before saving: {type(actual_scaler)}")

# 3. Correctly set up and fit the Model
actual_model = LogisticRegression(max_iter=200)
actual_model.fit(X_scaled, iris.target)
print(f"Verified Model Type before saving: {type(actual_model)}")

# 4. Save them to the exact files Uvicorn expects
joblib.dump(actual_model, 'iris_logistic_regression_model.pkl')
joblib.dump(actual_scaler, 'iris_scaler.pkl')

print("\nSuccess! Files have been forcefully corrected and overwritten.")