import streamlit as st

from dotenv import load_dotenv
from PyPDF2 import PdfReader
from PIL import Image
import fitz  # PyMuPDF
from langchain.text_splitter import CharacterTextSplitter
from langchain_community.embeddings import OpenAIEmbeddings, HuggingFaceInstructEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.memory import ConversationBufferMemory
from langchain.chains import ConversationalRetrievalChain
from langchain.chat_models import ChatOpenAI
from htmlTemplates import css, bot_template, user_template
from pdf2image import convert_from_bytes
import pytesseract  
from langchain_community.document_loaders import WebBaseLoader


def get_image_text(img):
    text = pytesseract.image_to_string(img)
    return text

def get_pdf_text(pdf_docs):
        text = ""
        for pdf in pdf_docs:
            pdf_reader = PdfReader(pdf)
            for page in pdf_reader.pages:
                page_text = page.extract_text()
                if page_text:
                    print(f"page_text: {page_text}")
                    text += page_text
                else:
                    print(f"page_text: else")
                    images = convert_from_bytes(pdf.read())
                    for image in images:
                        text += pytesseract.image_to_string(image)
        return text
    
def get_url_text(urls):
    text = ""
    for url in urls:
        loader = WebBaseLoader(url)
        documents = loader.load()
        for doc in documents:
            text += doc.page_content + "\n"
        
    return text
    
def get_text_chunks(text):
    text_splitter = CharacterTextSplitter(separator="\n", chunk_size=1000, chunk_overlap=200, length_function=len)
    chunks = text_splitter.split_text(text)
    return chunks
        
        
def get_vectorstore(text_chunks):
    embeddings = OpenAIEmbeddings()
    # embeddings = HuggingFaceInstructEmbeddings(model_name="hkunlp/instructor-xl")
    vector_store = FAISS.from_texts(texts=text_chunks, embedding=embeddings)
    return vector_store
    
def get_conversation_chain(vectorstore):
    memory = ConversationBufferMemory(memory_key='chat_history', return_messages=True)
    llm = ChatOpenAI()
    conversation = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=vectorstore.as_retriever(),
        memory=memory
    )
        
    return conversation

def handle_userinput(user_question):
    response = st.session_state.conversation({"question": user_question})
    st.session_state.chat_history = response['chat_history']
    messages = st.session_state.conversation.memory.chat_memory.messages
    for i in range(len(messages)-1, -1, -2):
        if i - 1 >= 0:
            st.write(user_template.replace("{{MSG}}", messages[i-1].content), unsafe_allow_html=True)
            st.write(bot_template.replace("{{MSG}}", messages[i].content), unsafe_allow_html=True)
            
            
def combine_texts(url=None, pdf_docs=None):
    combined_text = ""
    pdf_text = ""
    url_text = ""
    
    if pdf_docs:
        if pdf_docs[0].type in ["image/png", "image/jpeg"]:
            for img_file in pdf_docs:
                img = Image.open(img_file)
                pdf_text += get_image_text(img) + "\n"
        else:
            pdf_text = get_pdf_text(pdf_docs)
        
    if url:
        url_text = get_url_text(url.split("\n"))
        
    if pdf_text and url_text:
        combined_text = pdf_text + "\n" + url_text
    elif pdf_text:
        combined_text = pdf_text
    elif url_text:
        combined_text = url_text

    return combined_text

def main():
    load_dotenv()
    st.set_page_config(page_title="RAG based ChatBot", page_icon=":books:")
    st.write(css, unsafe_allow_html=True)
    
    if "conversation" not in st.session_state:
        st.session_state.conversation = None
        
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = None
    
    st.header("RAG based ChatBot :books:")
    user_question = st.text_input("Ask a question about your documents and get an answer.")
    if user_question:
        handle_userinput(user_question)
    
    # st.write(user_template.replace("{{MSG}}", "Hello, Robot."), unsafe_allow_html=True)
    # st.write(bot_template.replace("{{MSG}}", "I'm here to assist you with your PDF documents."), unsafe_allow_html=True)
    
    with st.sidebar:
        st.subheader("Your Documents")
        pdf_docs = st.file_uploader("Upload your PDFs or Images here and click 'Process'", accept_multiple_files=True, type=['pdf', 'png', 'jpg', 'jpeg'])
        url_input = st.text_area("Enter URL and click 'Process'")
        if st.button("Process"):
            with st.spinner("Processing..."):
                # get raw text from pdfs
                raw_text = combine_texts(pdf_docs=pdf_docs, url=url_input)
                st.write(raw_text)
                
                # get chunks 
                text_chunks = get_text_chunks(raw_text)
                st.write(text_chunks)
                
                # create vector store
                vectorstore = get_vectorstore(text_chunks)
                
                # create a conversational chain
                st.session_state.conversation = get_conversation_chain(vectorstore)
                
                # st.session_state.chat_history = []

if __name__ == "__main__":
    main()