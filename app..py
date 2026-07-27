# import streamlit as st
# import pandas as pd
# import numpy as np
# import joblib

# st.set_page_config(page_title="Mental Health Assessment & Mood Companion", page_icon="🧠", layout="wide")

# st.title("🧠 Mental Health Assessment & Mood Companion")
# st.write("An Interactive ML Web Application for Student Mental Health Analysis & Support.")

# page = st.sidebar.radio("Navigation", ["📊 Exploratory Data Analysis (EDA)", "🔮 Stress Assessment Predictor", "💬 Mood Companion Chatbot"])

# @st.cache_data
# def load_data():
#     return pd.read_csv("mental_health.csv.csv")

# if page == "📊 Exploratory Data Analysis (EDA)":
#     st.header("📊 Exploratory Data Analysis (EDA)")
#     try:
#         df = load_data()
#         st.subheader("Dataset Sample (Kaggle Dataset)")
#         st.dataframe(df.head(10))
        
#         col1, col2 = st.columns(2)
#         with col1:
#             st.subheader("Gender Distribution")
#             st.bar_chart(df['Choose your gender'].value_counts())
            
#         with col2:
#             st.subheader("Depression Cases Count")
#             st.bar_chart(df['Do you have Depression?'].value_counts())
            
#         st.subheader("Age Distribution of Students")
#         st.line_chart(df['Age'].value_counts().sort_index())
#     except Exception as e:
#         st.error("Please place 'mental_health.csv.csv' file in the root directory.")

# elif page == "🔮 Stress Assessment Predictor":
#     st.header("🔮 Student Stress Level Predictor")
#     st.write("Enter student details to predict the Stress Risk Index (Scale 0 to 3).")
    
#     col1, col2 = st.columns(2)
#     with col1:
#         age = st.number_input("Age", min_value=15, max_value=40, value=20)
#         cgpa = st.selectbox("CGPA Range", ["0.00 - 1.99", "2.00 - 2.49", "2.50 - 2.99", "3.00 - 3.49", "3.50 - 4.00"])
#         year = st.selectbox("Current Year of Study", ["Year 1", "Year 2", "Year 3", "Year 4"])
    
#     with col2:
#         gender = st.selectbox("Gender", ["Female", "Male"])
#         marital = st.selectbox("Marital Status", ["No", "Yes"])

#     cgpa_map = {"0.00 - 1.99": 1.0, "2.00 - 2.49": 2.25, "2.50 - 2.99": 2.75, "3.00 - 3.49": 3.25, "3.50 - 4.00": 3.75}
#     cgpa_val = cgpa_map[cgpa]
#     year_val = int(year.split(" ")[1])
#     gender_val = 1 if gender == "Female" else 0
#     marital_val = 1 if marital == "Yes" else 0

#     if st.button("Predict Mental Health Stress Index"):
#         try:
#             model = joblib.load("mental_health_model.pkl")
#             input_data = np.array([[age, cgpa_val, year_val, gender_val, marital_val]])
#             prediction = model.predict(input_data)[0]
#             pred_score = max(0.0, min(3.0, prediction))
            
#             st.success(f"Predicted Distress Index: **{pred_score:.2f} / 3.00**")
#             st.info("ℹ️ Model Evaluation Metric: Trained using Linear Regression ($R^2$ Score evaluation).")
#         except Exception as e:
#             st.error("Model file 'mental_health_model.pkl' not found.")

# elif page == "💬 Mood Companion Chatbot":
#     st.header("💬 Mood Companion AI")
#     st.write("Talk to your AI companion about how you are feeling today.")

#     if "messages" not in st.session_state:
#         st.session_state.messages = [
#             {"role": "assistant", "content": "Hi! I am your Mood Companion. How are you feeling today?"}
#         ]

#     for message in st.session_state.messages:
#         with st.chat_message(message["role"]):
#             st.write(message["content"])

#     if prompt := st.chat_input("Type your message here..."):
#         st.session_state.messages.append({"role": "user", "content": prompt})
#         with st.chat_message("user"):
#             st.write(prompt)

#         text = prompt.lower()
#         if any(w in text for w in ["sad", "depressed", "unhappy", "cry", "upset"]):
#             response = "I hear you. It's completely okay to feel sad sometimes. Try taking a short walk or talking to a close friend. You are not alone! ❤️"
#         elif any(w in text for w in ["exam", "stress", "study", "cgpa", "pressure", "anxious"]):
#             response = "Academic pressure can be really tough. Try breaking your tasks into small 25-minute study intervals (Pomodoro method). Take a deep breath! 🧘‍♂️"
#         elif any(w in text for w in ["happy", "good", "great", "awesome", "fine"]):
#             response = "That is wonderful to hear! Keep up the good mood and have a fantastic day! ✨"
#         else:
#             response = "Thank you for sharing your thoughts with me. Prioritizing your mental health is a strong step forward!"

#         st.session_state.messages.append({"role": "assistant", "content": response})
#         with st.chat_message("assistant"):
#             st.write(response)
import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from groq import Groq

# Page Configuration
st.set_page_config(
    page_title="Mental Health Assessment & Mood Companion",
    page_icon="🧠",
    layout="wide",
)

st.title("🧠 Mental Health Assessment & Mood Companion")
st.write(
    "An Interactive ML Web Application for Student Mental Health Analysis & Support."
)

# Navigation
page = st.sidebar.radio(
    "Navigation",
    [
        "📊 Exploratory Data Analysis (EDA)",
        "🔮 Stress Assessment Predictor",
        "💬 Mood Companion Chatbot",
    ],
)


# Helper Function to Load Dataset
@st.cache_data
def load_data():
    try:
        return pd.read_csv("mental_health.csv")
    except FileNotFoundError:
        return pd.read_csv("mental_health.csv.csv")


# -------------------------------------------------------------------
# PAGE 1: EDA
# -------------------------------------------------------------------
if page == "📊 Exploratory Data Analysis (EDA)":
    st.header("📊 Exploratory Data Analysis (EDA)")
    try:
        df = load_data()
        st.subheader("Dataset Sample (Kaggle Dataset)")
        st.dataframe(df.head(10))

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Gender Distribution")
            st.bar_chart(df["Choose your gender"].value_counts())

        with col2:
            st.subheader("Depression Cases Count")
            st.bar_chart(df["Do you have Depression?"].value_counts())

        st.subheader("Age Distribution of Students")
        st.line_chart(df["Age"].value_counts().sort_index())
    except Exception as e:
        st.error(
            "Please place 'mental_health.csv' in the application root directory."
        )

# -------------------------------------------------------------------
# PAGE 2: PREDICTOR
# -------------------------------------------------------------------
elif page == "🔮 Stress Assessment Predictor":
    st.header("🔮 Student Stress Level Predictor")
    st.write(
        "Enter student details to predict the Stress Risk Index (Scale 0 to 3)."
    )

    col1, col2 = st.columns(2)
    with col1:
        age = st.number_input("Age", min_value=15, max_value=40, value=20)
        cgpa = st.selectbox(
            "CGPA Range",
            [
                "0.00 - 1.99",
                "2.00 - 2.49",
                "2.50 - 2.99",
                "3.00 - 3.49",
                "3.50 - 4.00",
            ],
        )
        year = st.selectbox(
            "Current Year of Study", ["Year 1", "Year 2", "Year 3", "Year 4"]
        )

    with col2:
        gender = st.selectbox("Gender", ["Female", "Male"])
        marital = st.selectbox("Marital Status", ["No", "Yes"])

    cgpa_map = {
        "0.00 - 1.99": 1.0,
        "2.00 - 2.49": 2.25,
        "2.50 - 2.99": 2.75,
        "3.00 - 3.49": 3.25,
        "3.50 - 4.00": 3.75,
    }
    cgpa_val = cgpa_map[cgpa]
    year_val = int(year.split(" ")[1])
    gender_val = 1 if gender == "Female" else 0
    marital_val = 1 if marital == "Yes" else 0

    if st.button("Predict Mental Health Stress Index"):
        try:
            model = joblib.load("mental_health_model.pkl")
            input_data = np.array(
                [[age, cgpa_val, year_val, gender_val, marital_val]]
            )
            raw_pred = float(model.predict(input_data)[0])
            pred_score = max(0.0, min(3.0, raw_pred))

            st.success(
                f"Predicted Distress Index: **{pred_score:.2f} / 3.00**"
            )
            st.info(
                "ℹ️ Model Evaluation Metric: Trained using Linear Regression ($R^2$ Score evaluation)."
            )
        except Exception as e:
            st.error(
                "Model file 'mental_health_model.pkl' not found or failed to load."
            )

# -------------------------------------------------------------------
# PAGE 3: AI CHATBOT (Groq API Secrets)
# -------------------------------------------------------------------
elif page == "💬 Mood Companion Chatbot":
    st.header("💬 Mood Companion AI")
    st.write(
        "Talk to your AI companion about how you are feeling today. (Powered by Groq API)"
    )

    # Streamlit Secrets se API key check karna
    groq_api_key = st.secrets.get("GROQ_API_KEY") or os.environ.get(
        "GROQ_API_KEY"
    )

    if not groq_api_key:
        st.error(
            "⚠️ GROQ_API_KEY nahi mili! Streamlit Cloud Settings -> Secrets mein `GROQ_API_KEY` add karein."
        )
        st.stop()

    # Groq Client Initialization
    client = Groq(api_key=groq_api_key)

    # Chat History Maintain karna
    if "messages" not in st.session_state:
        st.session_state.messages = [
            {
                "role": "system",
                "content": "You are a warm, empathetic, and supportive mental health companion for university students. Give short, thoughtful, and encouraging advice.",
            },
            {
                "role": "assistant",
                "content": "Hi! I am your Mood Companion. How are you feeling today?",
            },
        ]

    # Show past messages (skip system instruction)
    for msg in st.session_state.messages:
        if msg["role"] != "system":
            with st.chat_message(msg["role"]):
                st.write(msg["content"])

    # User Input Handling
    if prompt := st.chat_input("Type your message here..."):
        # Append User Message
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.write(prompt)

        # Call Groq API for Assistant Response
        with st.chat_message("assistant"):
            try:
                response_container = st.empty()
                full_response = ""

                # Groq Model Call (llama-3.3-70b-versatile or llama3-8b-8192)
                completion = client.chat.completions.create(
                    model="llama-3.3-70b-versatile",
                    messages=[
                        {"role": m["role"], "content": m["content"]}
                        for m in st.session_state.messages
                    ],
                    temperature=0.7,
                    stream=True,
                )

                for chunk in completion:
                    content = chunk.choices[0].delta.content or ""
                    full_response += content
                    response_container.markdown(full_response + "▌")

                response_container.markdown(full_response)

                # Save Assistant Message to State
                st.session_state.messages.append(
                    {"role": "assistant", "content": full_response}
                )

            except Exception as e:
                st.error(f"Error connecting to AI Companion: {e}")
