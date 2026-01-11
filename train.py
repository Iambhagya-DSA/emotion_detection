import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.text import Tokenizer
from keras.preprocessing.sequence import pad_sequences
from keras.models import Sequential
from keras.layers import Embedding,LSTM,Dense,Dropout
import pickle
import pandas as pd

url = "https://docs.google.com/spreadsheets/d/120O4jMD7Mc-FqGVw4AX5m6kTP2eLgEA_e8xwOxTmSfE/export?format=csv&gid=1974830727"

data = pd.read_csv(url)

# Clean column names
data.columns = data.columns.str.strip().str.lower()

print(data.columns)
print(data.head())

x = data["text"]
y = data["label"]
#Tokenizing and padding
tokenizer = Tokenizer(num_words=5000,oov_token="<OOV>")
tokenizer.fit_on_texts(x)
sequences = tokenizer.texts_to_sequences(x)
x_pad = pad_sequences(sequences,maxlen=100)

#Train-test split
x_train,x_test,y_train,y_test = train_test_split(x_pad,y,
                                                 test_size=0.2,random_state=42)

#Building LSTM model
model = Sequential([
    Embedding(input_dim=5000,output_dim=128, input_length=100),
    LSTM(128),
    Dropout(0.5),
    Dense(64,activation="relu"),
    Dense(6,activation="softmax")])

# model compilation
model.compile(
    loss="sparse_categorical_crossentropy",
    optimizer="adam",
    metrics=["accuracy"]
)

# train model
model.fit(
    x_train,
    y_train,
    epochs=5,
    batch_size=64,
    validation_split=0.2)

#save model and tokenizer
model.save("emotion_model.h5")
with open("tokenizer.pkl","wb") as f:
    pickle.dump(tokenizer,f)
print("Model and tokenizer saved successfully!")
