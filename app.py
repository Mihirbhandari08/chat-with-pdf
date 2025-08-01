# Install these packages before running:
# pip install streamlit langchain langchain-google-genai langchain-community pypdf faiss-cpu

import streamlit as st
import google.generativeai as genai
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains import create_retrieval_chain
from langchain_core.prompts import ChatPromptTemplate
import tempfile
import asyncio
import sys
import os
# ...existing code...
from dotenv import load_dotenv

if sys.platform.startswith("win"):
    try:
        asyncio.get_event_loop()
    except RuntimeError:
        asyncio.set_event_loop(asyncio.new_event_loop())
# ...existing code...
# Load environment variables from .env file
load_dotenv()

# Get the API key from environment variables
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

if not GOOGLE_API_KEY:
    raise ValueError("GOOGLE_API_KEY not found. Please set it in your environment or .env file.")

# Configure Google API
os.environ["GOOGLE_API_KEY"] = GOOGLE_API_KEY
genai.configure(api_key=GOOGLE_API_KEY)
# ...existing code...

@st.cache_resource
def initialize_components():
    """Initialize LangChain components"""
    # Initialize embeddings
    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/embedding-001",
        google_api_key=GOOGLE_API_KEY
    )

    # Initialize LLM
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        google_api_key=GOOGLE_API_KEY,
        temperature=0.3
    )

    return embeddings, llm


@st.cache_data
def process_pdf_with_langchain(pdf_bytes, pdf_name):
    """Process PDF using LangChain"""
    try:
        # Save uploaded file temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
            tmp_file.write(pdf_bytes)
            tmp_file_path = tmp_file.name

        # Load PDF using LangChain
        loader = PyPDFLoader(tmp_file_path)
        documents = loader.load()

        # Split documents into chunks
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len,
        )
        chunks = text_splitter.split_documents(documents)

        # Clean up temp file
        os.unlink(tmp_file_path)

        return chunks

    except Exception as e:
        # Clean up temp file if it exists
        if 'tmp_file_path' in locals():
            try:
                os.unlink(tmp_file_path)
            except:
                pass
        raise e


def create_vector_store(chunks, embeddings):
    """Create FAISS vector store from document chunks"""
    if not chunks:
        return None

    vector_store = FAISS.from_documents(chunks, embeddings)
    return vector_store


def get_conversational_chain():
    """Create a conversational chain for Q&A"""

    system_prompt = (
        "You are an assistant for question-answering tasks. "
        "Use the following pieces of retrieved context to answer "
        "the question. If you don't know the answer, say that you "
        "don't know. Use three sentences maximum and keep the "
        "answer concise."
        "\n\n"
        "{context}"
    )

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{input}"),
    ])

    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        google_api_key=GOOGLE_API_KEY,
        temperature=0.3
    )

    question_answer_chain = create_stuff_documents_chain(llm, prompt)
    return question_answer_chain


def get_answer_from_pdf(question, vector_store):
    """Get answer from PDF using LangChain"""
    if not vector_store:
        return "No PDF content available. Please upload a PDF first."

    try:
        # Create retriever
        retriever = vector_store.as_retriever(search_kwargs={"k": 5})

        # Get conversational chain
        question_answer_chain = get_conversational_chain()

        # Create retrieval chain
        rag_chain = create_retrieval_chain(retriever, question_answer_chain)

        # Get response
        response = rag_chain.invoke({"input": question})

        return response["answer"]

    except Exception as e:
        return f"Error processing question: {str(e)}"


# 🎨 Streamlit UI
def main():
    st.set_page_config(
        page_title="PDF Q&A with LangChain & Gemini",
        page_icon="📄",
        layout="wide"
    )

    st.title("📄 PDF Q&A with LangChain & Google Gemini")
    st.markdown("Upload a PDF document and ask questions using advanced LangChain processing!")

    # Initialize components
    try:
        embeddings, llm = initialize_components()
        st.success("✅ LangChain components initialized successfully!")
    except Exception as e:
        st.error(f"❌ Error initializing components: {str(e)}")
        st.info("Please check your API key and internet connection.")
        return

    # File upload
    uploaded_file = st.file_uploader("Choose a PDF file", type="pdf")

    if uploaded_file is not None:
        # Process PDF
        with st.spinner("📖 Processing PDF with LangChain..."):
            try:
                pdf_bytes = uploaded_file.read()
                chunks = process_pdf_with_langchain(pdf_bytes, uploaded_file.name)

                st.success(f"✅ PDF processed successfully! Created {len(chunks)} text chunks.")

                # Create vector store
                with st.spinner("🔍 Creating vector embeddings..."):
                    vector_store = create_vector_store(chunks, embeddings)

                # Store in session state
                st.session_state.vector_store = vector_store
                st.session_state.pdf_name = uploaded_file.name
                st.session_state.chunks_count = len(chunks)

            except Exception as e:
                st.error(f"❌ Error processing PDF: {str(e)}")
                return

        # Display PDF info
        st.info(f"📑 **{st.session_state.pdf_name}** - {st.session_state.chunks_count} chunks created")

        # Question input
        question = st.text_input(
            "❓ Ask a question about the PDF:",
            placeholder="e.g., What are the main topics discussed in this document?"
        )

        if st.button("🔍 Get Answer", type="primary"):
            if question:
                with st.spinner("🤖 Searching and generating answer..."):
                    answer = get_answer_from_pdf(question, st.session_state.vector_store)

                    st.markdown("### 💡 Answer:")
                    st.write(answer)

                    # Show similar chunks used
                    if hasattr(st.session_state, 'vector_store') and st.session_state.vector_store:
                        with st.expander("📋 Relevant document chunks used"):
                            try:
                                docs = st.session_state.vector_store.similarity_search(question, k=3)
                                for i, doc in enumerate(docs):
                                    st.write(f"**Chunk {i + 1}** (Page {doc.metadata.get('page', 'Unknown')}):")
                                    st.write(doc.page_content[:300] + "...")
                                    st.write("---")
                            except Exception as e:
                                st.write(f"Could not retrieve chunks: {str(e)}")
            else:
                st.warning("⚠️ Please enter a question.")

    # Sidebar with information
    with st.sidebar:
        st.markdown("### 📖 How it works:")
        st.markdown("""
        1. **Upload** a PDF file
        2. **LangChain** splits it into chunks
        3. **Google Embeddings** create vectors
        4. **FAISS** enables semantic search
        5. **Gemini** generates contextual answers
        """)

        st.markdown("### ⚙️ LangChain Features:")
        st.markdown("""
        - 🔤 Smart text chunking
        - 🎯 Semantic similarity search
        - 🧠 Vector embeddings
        - 🔗 Document chain processing
        - 📊 FAISS vector database
        """)

        st.markdown("### 🔧 Required Packages:")
        st.markdown("""
        ```bash
        pip install streamlit
        pip install langchain
        pip install langchain-google-genai
        pip install langchain-community
        pip install pypdf
        pip install faiss-cpu
        ```
        """)

        if hasattr(st.session_state, 'chunks_count'):
            st.markdown("### 📊 Current Session:")
            st.markdown(f"""
            - **File:** {st.session_state.pdf_name}
            - **Chunks:** {st.session_state.chunks_count}
            - **Status:** Ready for questions
            """)


if __name__ == "__main__":
    main()