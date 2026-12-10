
import streamlit as st
from src.predict import predict_message

st.set_page_config(
    page_title="AI Spam Classifier",
    page_icon="📩",
    layout="centered"
)

st.title("📩 AI Spam Message Classifier")

st.write(
    "Enter an SMS or email message and let our "
    "machine learning model classify it."
)

st.divider()

message = st.text_area(
    "Enter your message",
    placeholder="Example: Congratulations! You have won a free prize...",
    height=150
)

if st.button("Analyze Message", type="primary"):

    if not message.strip():
        st.warning("Please enter a message first.")

    else:
        try:
            result = predict_message(message)

            st.subheader("Analysis Result")

            if result["prediction"] == "SPAM":
                st.error("🚨 This message is classified as SPAM.")
            else:
                st.success("✅ This message is classified as HAM.")

            st.metric(
                "Spam probability",
                f"{result['spam_probability']:.2%}"
            )

            st.progress(result["spam_probability"])

            st.caption(
                f"Model confidence: {result['confidence']:.2%}"
            )

            st.info(
                "Predictions are statistical estimates, "
                "not guarantees that a message is safe."
            )

        except FileNotFoundError as error:
            st.error(str(error))

        except Exception as error:
            st.error(f"Something went wrong: {error}")

st.divider()

st.caption("Built with Python, Scikit-learn and Streamlit.")
