from dotenv import load_dotenv
import streamlit as st
from PyPDF2 import PdfReader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import FAISS
from langchain.chains import RetrievalQA
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.llms import HuggingFacePipeline
from transformers import pipeline


def main():
    load_dotenv()
    st.set_page_config(page_title="Ask your PDF")
    st.header("Ask your PDF 💬")
    
    # Upload PDF
    pdf = st.file_uploader("Upload your PDF", type="pdf")
    
    # Process PDF only once per session
    if pdf is not None and "qa" not in st.session_state:
        pdf_reader = PdfReader(pdf)
        text = ""
        for page in pdf_reader.pages:
            if page.extract_text():
                text += page.extract_text()
        
        # Split text into chunks
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
        chunks = text_splitter.split_text(text)
        
        # Create embeddings and FAISS index
        embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        knowledge_base = FAISS.from_texts(chunks, embeddings)

        # Load HuggingFace LLM pipeline
        hf_pipeline = pipeline("text2text-generation", model="google/flan-t5-base")
        llm = HuggingFacePipeline(pipeline=hf_pipeline)

        # Build RetrievalQA chain
        qa = RetrievalQA.from_chain_type(
            llm=llm,
            retriever=knowledge_base.as_retriever(),
            chain_type="stuff"
        )

        # Store in session state for persistence
        st.session_state.knowledge_base = knowledge_base
        st.session_state.qa = qa
        st.session_state.chat_history = []  # store all previous questions & answers

    # Show chat interface if QA chain exists
    if "qa" in st.session_state:
        user_question = st.text_input("Ask a question about your PDF:", key="user_input")

        # When user enters a question
        if st.button("Ask"):
            if user_question.strip() != "":
                response = st.session_state.qa.run(user_question.strip())
                
                # Save to chat history
                st.session_state.chat_history.append({
                    "question": user_question.strip(),
                    "answer": response
                })

        # Display all previous questions and answers
        if st.session_state.chat_history:
            st.markdown("---")
            st.subheader("Conversation History")
            for entry in reversed(st.session_state.chat_history):
                st.markdown(f"**Q:** {entry['question']}")
                st.markdown(f"**A:** {entry['answer']}")
                st.markdown("---")


if __name__ == '__main__':
    main()

