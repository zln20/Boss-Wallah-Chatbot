import streamlit as st
from rag import load_rag_pipeline

st.title("Boss Wallah Support Chatbot")
st.write("Ask me anything about Boss Wallah courses!")

# Load RAG pipeline once
qa_chain = load_rag_pipeline()

# Chat UI
user_input = st.text_input("Type your question here...")

if st.button("Ask"):
    if user_input.strip():
        response = qa_chain.run(user_input)
        st.write("**Answer:**")
        st.write(response)
    else:
        st.warning("Please enter a question.")
