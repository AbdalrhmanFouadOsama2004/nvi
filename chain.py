import os
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import FAISS
from langchain.chains import RetrievalQA
from langchain.llms import HuggingFacePipeline
from langchain.prompts import PromptTemplate
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline
import torch

def load_vectorstore():
    """Load the pre-computed FAISS vector store"""
    
    print("📚 Loading vector store...")
    
    # Determine device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Load embeddings
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={'device': device}
    )
    
    # Load vector store
    vectorstore = FAISS.load_local(
        "faiss_index", 
        embeddings,
        allow_dangerous_deserialization=True
    )
    
    print(f"✅ Vector store loaded with {vectorstore.index.ntotal} vectors")
    return vectorstore

def create_llm():
    """Create the LLM pipeline"""
    
    print("🤖 Loading LLM...")
    
    # Use smaller model for faster inference
    model_name = "google/flan-t5-small"
    
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    
    # Move to GPU if available
    if torch.cuda.is_available():
        model = model.cuda()
        print("✅ Model moved to GPU")
    
    # Create pipeline
    pipe = pipeline(
        "text2text-generation",
        model=model,
        tokenizer=tokenizer,
        max_length=512,
        min_length=30,
        temperature=0.3,
        do_sample=True,
        top_p=0.85,
        repetition_penalty=1.1
    )
    
    llm = HuggingFacePipeline(pipeline=pipe)
    print("✅ LLM loaded successfully")
    
    return llm

def create_rag_chain():
    """Create the complete RAG chain"""
    
    print("\n" + "=" * 50)
    print("🔗 Creating RAG Chain")
    print("=" * 50)
    
    # Load vector store
    vectorstore = load_vectorstore()
    
    # Create retriever
    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 3}
    )
    
    # Create LLM
    llm = create_llm()
    
    # Custom prompt template for agricultural context
    template = """You are an expert agricultural assistant. Use the following pieces of context to answer the question at the end. 
    If you don't know the answer, just say that you don't know, don't try to make up an answer.
    
    Context: {context}
    
    Question: {question}
    
    Answer the question in a helpful, informative way about farming, crops, or agriculture:"""
    
    prompt = PromptTemplate(
        template=template,
        input_variables=["context", "question"]
    )
    
    # Create chain
    chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True,
        chain_type_kwargs={"prompt": prompt}
    )
    
    print("✅ RAG Chain created successfully!")
    
    return chain

# Test the chain
if __name__ == "__main__":
    chain = create_rag_chain()
    
    # Test questions
    test_questions = [
        "How do I control aphids?",
        "What conditions do tomatoes need?",
        "Tell me about powdery mildew"
    ]
    
    print("\n🧪 Testing chain...")
    for q in test_questions:
        print(f"\nQ: {q}")
        result = chain.invoke({"query": q})
        print(f"A: {result['result']}")