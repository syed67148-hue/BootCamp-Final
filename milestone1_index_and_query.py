# milestone1_index_and_query.py

import os
import pickle
from pathlib import Path
from dotenv import load_dotenv
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import FAISS
from langchain.chains import RetrievalQA
from langchain.chat_models import ChatGoogleGenerativeAI  # keep for Gemini answer generation

# Load environment variables
load_dotenv()
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")  # Gemini API key

DATA_DIR = Path("data")
DB_DIR = Path("db")
META_FILE = DATA_DIR / "metadata.pkl"

DB_DIR.mkdir(exist_ok=True)

def build_index():
    print("🔹 Building FAISS index...")
    documents = []
    metadatas = []

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=100
    )

    pdf_files = list(DATA_DIR.glob("*.pdf"))
    if not pdf_files:
        print("⚠️ No PDF files found in data/")
        return

    for pdf_path in pdf_files:
        from langchain_community.document_loaders import PyPDFLoader
        loader = PyPDFLoader(str(pdf_path))
        doc = loader.load()
        chunks = text_splitter.split_documents(doc)
        documents.extend(chunks)
        metadatas.extend([{"source": pdf_path.name}] * len(chunks))
        print(f"✅ Processed {pdf_path.name} with {len(chunks)} chunks.")

    # Use HuggingFace embeddings (free, no quota)
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

    vectorstore = FAISS.from_documents(documents, embeddings)
    vectorstore.save_local(DB_DIR)

    # Save metadata
    with open(META_FILE, "wb") as f:
        pickle.dump(metadatas, f)

    print(f"✅ Indexed {len(documents)} total chunks from {len(pdf_files)} PDFs.")

def query_index(query):
    if not DB_DIR.exists() or not META_FILE.exists():
        print("⚠️ No index found. Please run with --index first.")
        return

    # Load FAISS vectorstore
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vectorstore = FAISS.load_local(DB_DIR, embeddings)
    retriever = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": 4})

    # Load metadata
    with open(META_FILE, "rb") as f:
        metadatas = pickle.load(f)

    # Use Gemini for answer generation (optional)
    llm = ChatGoogleGenerativeAI(model="chat-bison-001", api_key=GOOGLE_API_KEY)

    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever,
        return_source_documents=True
    )

    result = qa_chain({"query": query})
    answer = result["result"]
    sources = [doc.metadata.get("source") for doc in result["source_documents"]]

    print(f"\nAnswer:\n{answer}")
    print(f"Sources: {sources}\n")

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", action="store_true", help="Build FAISS index")
    parser.add_argument("--query", type=str, help="Query the index")
    args = parser.parse_args()

    if args.index:
        build_index()
    elif args.query:
        query_index(args.query)
    else:
        # Interactive Q&A
        while True:
            user_query = input("\nQuery: ")
            if user_query.lower() in ["exit", "quit"]:
                print("👋 Goodbye!")
                break
            query_index(user_query)

if __name__ == "__main__":
    main()
