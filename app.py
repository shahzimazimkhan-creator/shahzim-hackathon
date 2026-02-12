# app.py
# Streamlit RAG-based AI Tutor for Physical AI & Humanoid Robotics

import streamlit as st
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.document_loaders import TextLoader
from langchain.vectorstores import Chroma
from langchain.embeddings import OpenAIEmbeddings
from langchain.chains import RetrievalQA
from langchain.chat_models import ChatOpenAI
from gtts import gTTS
import os

st.set_page_config(page_title="🤖 Humanoid AI Tutor", layout="wide")
st.title("🤖 Humanoid AI Tutor")
st.write("Ask questions about Physical AI & Humanoid Robotics!")

# Load book
loader = TextLoader("physical_ai_book.txt")
documents = loader.load()

# Split into chunks
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
docs = text_splitter.split_documents(documents)

# Create embeddings
embeddings = OpenAIEmbeddings()
vectorstore = Chroma.from_documents(docs, embeddings, persist_directory="./book_db")
vectorstore.persist()

# Create Retrieval QA
qa = RetrievalQA.from_chain_type(
    llm=ChatOpenAI(temperature=0),
    retriever=vectorstore.as_retriever()
)

# User input
query = st.text_input("Ask your question here:")

if query:
    response = qa.run(query)
    st.markdown(f"**AI Tutor:** {response}")

    # Optional TTS
    tts = gTTS(response)
    tts.save("answer.mp3")
    st.audio("answer.mp3")
