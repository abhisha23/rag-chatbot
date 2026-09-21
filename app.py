import streamlit as st
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
import tempfile
import os

# ---- API KEY ----
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
llm = ChatGroq(model="openai/gpt-oss-20b", api_key=GROQ_API_KEY, temperature=0.3)

# ---- PAGE CONFIG ----
st.set_page_config(page_title="RAG Document Chatbot", page_icon="🤖", layout="wide")

# ---- SIDEBAR ----
with st.sidebar:
    st.title("🤖 RAG Chatbot")
    st.markdown("---")
    st.markdown("### How it works")
    st.markdown("1. 📄 Upload a PDF")
    st.markdown("2. 🔍 AI reads & indexes it")
    st.markdown("3. 💬 Ask anything about it")
    st.markdown("---")
    st.markdown("**Built with:**")
    st.markdown("- LangChain")
    st.markdown("- HuggingFace Embeddings")
    st.markdown("- FAISS")
    st.markdown("- Groq (OpenAI GPT-OSS)")
    st.markdown("- Streamlit")

# ---- MAIN ----
st.title("🤖 RAG Document Chatbot")
st.markdown("Upload a PDF and chat with it using AI!")

# ---- CHAT HISTORY ----
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "chain" not in st.session_state:
    st.session_state.chain = None

# ---- FILE UPLOAD ----
uploaded_file = st.file_uploader("📄 Upload your PDF", type="pdf")

if uploaded_file is not None and st.session_state.chain is None:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
        tmp_file.write(uploaded_file.read())
        tmp_path = tmp_file.name

    with st.spinner("🔍 Reading and indexing your PDF..."):
        loader = PyPDFLoader(tmp_path)
        documents = loader.load()

        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        chunks = splitter.split_documents(documents)

        embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        vectorstore = FAISS.from_documents(chunks, embeddings)
        retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

        llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0.3)

        prompt = ChatPromptTemplate.from_template("""
        Answer the question based only on the following context:
        {context}

        Question: {question}
        """)

        st.session_state.chain = (
            {"context": retriever, "question": RunnablePassthrough()}
            | prompt
            | llm
            | StrOutputParser()
        )

    st.success("✅ PDF processed! Ask your questions below.")

# ---- CHAT INTERFACE ----
if st.session_state.chain is not None:
    # Display chat history
    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.write(message["content"])

    # Chat input
    question = st.chat_input("Ask a question about your document...")

    if question:
        # Show user message
        with st.chat_message("user"):
            st.write(question)
        st.session_state.chat_history.append({"role": "user", "content": question})

        # Get answer
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                result = st.session_state.chain.invoke(question)
                st.write(result)
        st.session_state.chat_history.append({"role": "assistant", "content": result})
