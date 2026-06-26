import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

class IrisInput(BaseModel):
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float

app = FastAPI(title="Iris Flower Classification API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ----------------------------------------------------
# SAFE LOADING ZONE
# ----------------------------------------------------
try:
    # Explicitly load them into completely distinct backend names
    loaded_ml_model = joblib.load('iris_logistic_regression_model.pkl')
    loaded_data_scaler = joblib.load('iris_scaler.pkl')
    
    print("\n--- DIAGNOSTIC CHECK ON STARTUP ---")
    print(f"Loaded Model Type: {type(loaded_ml_model)}")
    print(f"Loaded Scaler Type: {type(loaded_data_scaler)}")
    print("-----------------------------------\n")

except FileNotFoundError:
    raise RuntimeError("Missing pipeline .pkl files in D:\\project directory!")

@app.get("/")
def read_root():
    return {"status": "Online"}

@app.post("/predict")
def predict_species(data: IrisInput):
    try:
        # Convert incoming JSON payload attributes into a structured 2D array matrix
        raw_features = np.array([[
            data.sepal_length, 
            data.sepal_width, 
            data.petal_length, 
            data.petal_width
        ]])
        
        # 1. Scale data parameters using the dedicated scaler object instance explicitly
        features_scaled = loaded_data_scaler.transform(raw_features)
        
        # 2. Extract classification array values from the underlying ML model object directly
        prediction = loaded_ml_model.predict(features_scaled)[0]
        
        target_names = ['setosa', 'versicolor', 'virginica']
        predicted_species = target_names[int(prediction)]
        
        return {
            "prediction_id": int(prediction),
            "predicted_species": predicted_species
        }
    except Exception as e:
        # Returns clear structural tracking errors back straight into your browser engine context
        raise HTTPException(status_code=500, detail=f"Runtime Pipeline Failure: {str(e)}")