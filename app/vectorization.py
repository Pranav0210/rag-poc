"""
This module handles vectorization and querying of documents using Pinecone and Google Gemini embeddings.
"""

import os
import logging
import uuid
from dotenv import load_dotenv
from pinecone import Pinecone
from langchain.text_splitter import RecursiveCharacterTextSplitter
# --- 1. Import the Google embeddings class ---
from langchain_google_genai import GoogleGenerativeAIEmbeddings

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

load_dotenv()

# --- 2. Load all required environment variables ---
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
PINECONE_ENVIRONMENT = os.getenv("PINECONE_ENVIRONMENT")
PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

# Check that all keys are present
if not all([PINECONE_API_KEY, PINECONE_ENVIRONMENT, PINECONE_INDEX_NAME, GOOGLE_API_KEY]):
    logging.error("Missing one or more required environment variables (PINECONE_*, GOOGLE_API_KEY).")
    # You might want to raise an exception to stop the app from starting
    # raise ValueError("Missing required environment variables")

try:
    pc = Pinecone(
        api_key=PINECONE_API_KEY,
        environment=PINECONE_ENVIRONMENT,
    )
    
    # --- 3. Swap OpenAI embeddings for Google Gemini embeddings ---
    # This is the standard Google embedding model
    embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001") 
    
    index = pc.Index(PINECONE_INDEX_NAME)
    # Check index connection
    index.describe_index_stats()
    logging.info(f"Successfully connected to Pinecone index '{PINECONE_INDEX_NAME}'.")

except Exception as e:
    logging.error(f"Error initializing Pinecone or Google Embeddings: {e}")
    # This will likely fail if the index has the wrong dimension
    logging.error("CRITICAL: Ensure your Pinecone index is configured for 768 dimensions.")
    index = None
    embeddings = None


text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)


def create_vector_store(documents, document_id, bot_id):
    """Creates a vector store in Pinecone from the provided documents."""
    if not index:
        logging.error("Pinecone index is not initialized. Aborting vector creation.")
        return

    try:
        split_docs = text_splitter.split_documents(documents)
        logging.info(f"Splitting document {document_id} into {len(split_docs)} chunks.")

        # --- Improvement: Batch uploads for efficiency ---
        vectors_to_upsert = []
        for i, doc in enumerate(split_docs):
            metadata = {
                "bot_id": bot_id,
                "chunk_id": f"{bot_id}_{document_id}_chunk_{i}",
                "text": doc.page_content,
            }
            
            # This now uses Google's embedding model
            vector = embeddings.embed_query(doc.page_content)
            
            vectors_to_upsert.append({
                "id": str(uuid.uuid4()), 
                "values": vector, 
                "metadata": metadata
            })

        # Upsert in batches of 100
        batch_size = 100
        for i in range(0, len(vectors_to_upsert), batch_size):
            batch = vectors_to_upsert[i:i+batch_size]
            logging.info(f"Upserting batch {i//batch_size + 1} with {len(batch)} vectors.")
            index.upsert(vectors=batch)
        
        logging.info(f"Successfully vectorized and stored document {document_id}.")

    except Exception as e:
        logging.error(f"Error during Pinecone upsert for doc {document_id}: {e}")
        # This is where the 1536 vs 768 dimension error will appear!
        logging.error("Please ensure your Pinecone index is deleted and re-created with dimension=768.")


def query_vector_store(bot_id: str, query: str, top_k=5):
    """Queries the vector store for relevant documents based on the input query and bot ID."""
    if not index:
        logging.error("Pinecone index is not initialized. Cannot query.")
        return []

    try:
        # This now uses Google's embedding model
        query_vector = embeddings.embed_query(query)

        response = index.query(
            vector=query_vector,
            top_k=top_k,
            include_metadata=True,
            filter={
                "bot_id": bot_id
            }
        )
        
        # Use .get("matches", []) for safety in case of no results
        results = [
            {
                "score": match["score"],
                "text": match["metadata"].get("text"),
                "chunk_id": match["metadata"].get("chunk_id"),
                "bot_id": match["metadata"].get("bot_id")
            }
            for match in response.get("matches", [])
        ]
        
        logging.info(f"Found {len(results)} results for query: '{query}'")
        
        return results

    except Exception as e:
        logging.error(f"Error during Pinecone query: {e}")
        logging.error("This may also be a vector dimension mismatch error.")
        return []