import streamlit as st
import joblib

# Load the trained model and vectorizer
model = joblib.load('sentiment_model.pkl')
vectorizer = joblib.load('vectorizer.pkl')

# Streamlit App
st.title("Sentiment Analysis App")
st.write("Enter a sentence below to predict the sentiment:")

# Text input
user_input = st.text_input("Your Text:", placeholder="Type here...")

# Predict button
if st.button("Predict Sentiment"):
    if user_input.strip() == "":
        st.warning("Please enter some text.")
    else:
        # Vectorize and predict
        transformed_input = vectorizer.transform([user_input])
        prediction = model.predict(transformed_input)[0]

        # Map numeric prediction to sentiment labels
        label_map = {0: "Negative", 1: "Positive"}
        st.success(f"**Predicted Sentiment:** {label_map[prediction]}")
