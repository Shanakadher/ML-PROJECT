import streamlit as st
import numpy as np
import joblib
import pandas as pd

# Load model and scaler
model = joblib.load("instagram_model.pkl")
scaler = joblib.load("scaler.pkl")

st.title("Instagram Engagement Prediction App")

st.write("Fill in the post details to predict engagement level")

media_type = st.selectbox(
    "Media Type",
    ["Image", "Video", "Carousel"]
)

likes = st.number_input("Likes", min_value=0)
comments = st.number_input("Comments", min_value=0)
shares = st.number_input("Shares", min_value=0)
saves = st.number_input("Saves", min_value=0)
reach = st.number_input("Reach", min_value=0)
impressions = st.number_input("Impressions", min_value=0)
caption_length = st.number_input("Caption Length", min_value=0)
hashtag_count = st.number_input("Hashtag Count", min_value=0)
followers_gained = st.number_input("Followers Gained", min_value=0)

traffic_source = st.selectbox(
    "Traffic Source",
    ["Explore", "Hashtags", "Home", "Profile"]
)

content_category = st.selectbox(
    "Content Category",
    ["Education", "Entertainment", "Promotion", "Lifestyle"]
)

media_type_map = {"Image": 0, "Video": 1, "Carousel": 2}
traffic_source_map = {"Explore": 0, "Hashtags": 1, "Home": 2, "Profile": 3}
content_category_map = {
    "Education": 0,
    "Entertainment": 1,
    "Promotion": 2,
    "Lifestyle": 3
}

media_type = media_type_map[media_type]
traffic_source = traffic_source_map[traffic_source]
content_category = content_category_map[content_category]

if st.button("Predict Engagement Level"):

    input_data = np.array([[ 
        media_type,
        likes,
        comments,
        shares,
        saves,
        reach,
        impressions,
        caption_length,
        hashtag_count,
        followers_gained,
        traffic_source,
        content_category
    ]])

    input_scaled = scaler.transform(input_data)

    prediction = model.predict(input_scaled)

    st.success(f"Predicted Engagement Level: *{prediction[0]}*")