import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from gtts import gTTS

faq_data = {
    "What is Streamlit?": "Streamlit is a Python framework used to build web applications.",
    "How do I install Streamlit?": "You can install Streamlit using: pip install streamlit",
    "What is Python?": "Python is a popular programming language.",
    "What is Java?": "Java is a high-level object-oriented programming language.",
    "What is HTML?": "HTML is used to create web pages.",
    "What is CSS?": "CSS is used to style web pages.",
    "What is Machine Learning?": "Machine Learning is a branch of AI."
}

def preprocess(text):
    return text.lower().strip()

questions = list(faq_data.keys())
answers = list(faq_data.values())

processed_questions = [preprocess(q) for q in questions]

vectorizer = TfidfVectorizer()
faq_vectors = vectorizer.fit_transform(processed_questions)

def get_answer(user_question):
    user_question = preprocess(user_question)

    user_vector = vectorizer.transform([user_question])
    similarity_scores = cosine_similarity(user_vector, faq_vectors)

    best_match_index = similarity_scores.argmax()
    score = similarity_scores[0][best_match_index]

    if score >= 0.6:
        return answers[best_match_index]
    else:
        return "Sorry, I don't have information about that question."

st.set_page_config(page_title="FAQ Chatbot")

st.title("FAQ Chatbot")

if "answer" not in st.session_state:
    st.session_state.answer = ""

user_input = st.text_input("Enter your question")

col1, col2, col3 = st.columns(3)

with col1:
    if st.button("Ask"):
        if user_input:
            st.session_state.answer = get_answer(user_input)

with col2:
    if st.button("Speak"):
        if st.session_state.answer:
            tts = gTTS(text=st.session_state.answer, lang="en")
            tts.save("answer.mp3")

            with open("answer.mp3", "rb") as audio_file:
                st.audio(audio_file.read(), format="audio/mp3")

with col3:
    if st.button("Clear"):
        st.session_state.answer = ""
        st.rerun()

if st.session_state.answer:
    st.success(st.session_state.answer)