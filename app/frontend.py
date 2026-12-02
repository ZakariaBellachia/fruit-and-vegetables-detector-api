import streamlit as st
import requests
import os

API_URL = os.getenv("API_URL", "http://backend:8000/predict")

st.title("Fruits and Vegetables Detection")

uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

if st.button("Predict"):
    if uploaded_file is None:
        st.warning("Please upload an image first!")

    else:
        image_bytes = uploaded_file.getvalue()

        st.image(
            image_bytes,
            caption="Uploaded Image",
            width=400
        )

        files = {
            "file": (
                uploaded_file.name,
                image_bytes,
                uploaded_file.type
            )
        }

        try:
            response = requests.post(API_URL, files=files)

            if response.status_code == 200:
                result = response.json()

                if "predicted_label" in result:
                    st.success("Prediction completed successfully!")

                    label = result["predicted_label"].upper()
                    confidence = result["confidence"]

                    st.subheader("Result")
                    st.write(f"Prediction: {label}")
                    st.write(f"Confidence: {confidence}%")

                else:
                    st.error("Prediction failed!")
                    st.write(result.get("error", result))

            else:
                st.error(f"Backend error: {response.status_code}")
                st.write(response.text)

        except requests.exceptions.RequestException as e:
            st.error(f"Connection error: {e}")



