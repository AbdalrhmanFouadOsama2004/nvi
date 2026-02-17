
import os
import time
from langchain.document_loaders import TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import FAISS
import torch

def create_vectorstore():
    """Create and save FAISS vector store from agricultural documents"""
    
    print("=" * 50)
    print("🌾 Creating Agricultural Knowledge Base")
    print("=" * 50)
    
    # Check device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    # Load documents
    print("\n📄 Loading documents...")
    loader = TextLoader("data/agriculture.txt", encoding="utf-8")
    documents = loader.load()
    print(f"Loaded {len(documents)} document(s)")
    
    # Split documents
    print("\n✂️ Splitting documents into chunks...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        length_function=len,
        separators=["\n\n", "\n", " ", ""]
    )
    
    texts = text_splitter.split_documents(documents)
    print(f"Created {len(texts)} text chunks")
    
    # Create embeddings
    print("\n🧠 Creating embeddings...")
    start_time = time.time()
    
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={'device': device},
        encode_kwargs={'batch_size': 32}
    )
    
    # Create vector store
    print("\n🔍 Building FAISS index...")
    vectorstore = FAISS.from_documents(texts, embeddings)
    
    # Save vector store
    print("\n💾 Saving vector store...")
    vectorstore.save_local("faiss_index")
    
    print(f"\n✅ Vector store created successfully!")
    print(f"   Total chunks: {len(texts)}")
    print(f"   Time taken: {time.time() - start_time:.2f} seconds")
    print(f"   Index saved to: faiss_index/")
    
    return vectorstore

if __name__ == "__main__":
    create_vectorstore()