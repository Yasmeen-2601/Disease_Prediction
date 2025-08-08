import pandas as pd
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib
# read csv file
df=pd.read_csv("diabetes.csv")
x=df.drop('Outcome',axis=1)
y=df['Outcome']
scaler=StandardScaler()
x_scaled=scaler.fit_transform(x)
joblib.dump(scaler,"diabetes_scaler.pkl")
x_train,x_test,y_train,y_test=train_test_split(x_scaled,y,test_size=0.2)
model=tf.keras.Sequential([
    tf.keras.layers.Dense(32,activation='relu',input_shape=(x.shape[1],)),
    tf.keras.layers.Dense(16,activation='relu'),
    tf.keras.layers.Dense(1,activation='sigmoid')
])
model.compile(optimizer='adam',loss='binary_crossentropy',metrics=['accuracy'])
model.fit(x_train,y_train,epochs=25,batch_size=16)
model.save("diabetes_model.h5")