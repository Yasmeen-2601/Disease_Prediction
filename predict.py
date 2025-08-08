import tensorflow as tf
import joblib
import numpy as np
heart_model = tf.keras.models.load_model("heart_model.h5")
scaler_model = joblib.load("heart_scaler.pkl")
def predict_heart_disease(features: list):
    data = np.array([features])
    data_scaled = scaler_model.transform(data)
    predict = heart_model.predict(data_scaled)
    return float(predict[0][0])
diabetes_model = tf.keras.models.load_model("diabetes_model.h5")
scaler_diabetes_model = joblib.load("diabetes_scaler.pkl")
def predict_diabetes(features: list):
    data = np.array([features])
    data_scaled = scaler_diabetes_model.transform(data)
    predict = diabetes_model.predict(data_scaled)
    return float(predict[0][0])