import streamlit as st
import pickle
from keras.models import load_model
from keras.preprocessing.sequence import pad_sequences

#load model and tokenizer
model = load_model("emotion_model.h5")
with open("tokenizer.pkl","rb") as f:
    tokenizer = pickle.load(f)

#label mapping
label_map = {
    0:"Anger",
    1:"Fear",
    2:"Joy",
    3:"Love",
    4:"Sadness",
    5:"Surprise"
}

#streamlit UI + Prediction
st.title("💬Emotion Detection Using Deep Learning")
text = st.text_area("Enter text")
if st.button("Predict Emotion"):
    seq = tokenizer.texts_to_sequences([text])
    padded = pad_sequences(seq, maxlen=100)
    prediction = model.predict(padded)
    predicted_label=prediction.argmax()
    confidence = prediction.max()
    st.success(f"Confidence:{confidence:.2f}")