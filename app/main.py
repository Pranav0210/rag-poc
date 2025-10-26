"""Main application file for the Single Bot Knowledge Base API using FastAPI."""

import os
import uuid
from typing import List
from datetime import datetime

import uvicorn
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import pymongo
from dotenv import load_dotenv

from langchain_google_genai import ChatGoogleGenerativeAI

# --- Assumed External Imports ---
# These files MUST exist in the same directory
try:
    from doc_loaders import load_documents
    from vectorization import create_vector_store, query_vector_store
except ImportError:
    print("=" * 50)
    print("ERROR: Could not import 'doc_loaders.py' or 'pinecone_vec.py'.")
    print("Please make sure these files exist and contain the required functions.")
    print("=" * 50)
    exit()
# ----------------------------------

load_dotenv()

# --- Configuration ---
MONGO_URI = os.getenv("MONGO_URI")
UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# --- Single Bot Configuration ---
SINGLE_BOT_ID = "main_knowledge_base_bot_v1"
SINGLE_BOT_NAME = "Main Knowledge Bot"
SINGLE_BOT_METADATA = "A unified knowledge base assistant."

# --- Database & LLM Setup ---
try:
    mongo_client = pymongo.MongoClient(MONGO_URI)
    db = mongo_client["document_store"]
    documents_collection = db["documents"]
    bot_collection = db["bots"]
    messages_collection = db["messages"]
    mongo_client.server_info()
    print("MongoDB connection successful.")
except Exception as e:
    print(f"Error connecting to MongoDB: {e}")
    mongo_client = None

# Check for essential API keys
if not os.getenv("GOOGLE_API_KEY"):
    raise ValueError("GOOGLE_API_KEY not found in .env file.")

# llm = OpenAI()
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", convert_system_message_to_human=True)
# --- FastAPI App Initialization ---
app = FastAPI(
    title="Single Bot Knowledge Base API",
    description="API to manage and chat with a single, unified knowledge bot.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:8080"], # Or your correct port
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Pydantic Models ---
class ChatQuery(BaseModel):
    query: str


class UploadStatus(BaseModel):
    message: str
    uploaded_files: List[str]


class ChatHistoryMessage(BaseModel):
    from_user: str
    message: str
    timestamp: str


class ChatHistory(BaseModel):
    messages: List[ChatHistoryMessage]


# --- Bot Initialization (on startup) ---
@app.on_event("startup")
def startup_event():
    """
    On application startup, check if the single bot exists in the database.
    If not, create its entries.
    """
    if mongo_client:
        bot = bot_collection.find_one({"bot_id": SINGLE_BOT_ID})
        if not bot:
            print(f"Creating entry for single bot (ID: {SINGLE_BOT_ID})...")
            bot_data = {
                "bot_id": SINGLE_BOT_ID,
                "bot_name": SINGLE_BOT_NAME,
                "bot_metadata": SINGLE_BOT_METADATA,
                "created_at": datetime.now().isoformat(),
            }
            bot_collection.insert_one(bot_data)

        messages = messages_collection.find_one({"bot_id": SINGLE_BOT_ID})
        if not messages:
            print(f"Initializing message history for bot (ID: {SINGLE_BOT_ID})...")
            messages_collection.insert_one({"bot_id": SINGLE_BOT_ID, "messages": []})

        print("Bot initialization complete.")
    else:
        print("WARNING: MongoDB not connected. Bot initialization skipped.")


# --- Helper Function: File Processing ---
async def _process_and_upload_files(files: List[UploadFile], bot_id: str):
    """
    Processes uploaded files, adds them to the vector store, and logs them.
    This function contains the file-handling logic you wanted to preserve.
    """
    processed_filenames = []
    if not mongo_client:
        raise HTTPException(
            status_code=500, detail="Database connection not available."
        )

    for file in files:
        document_id = str(uuid.uuid4())
        file_type = os.path.splitext(file.filename)[-1].lower().replace(".", "")
        file_path = os.path.join(UPLOAD_FOLDER, f"{document_id}.{file_type}")

        try:
            # Read file content from FastAPI's UploadFile
            file_content = await file.read()

            # Save file temporarily for doc_loaders
            with open(file_path, "wb") as f_out:
                f_out.write(file_content)

            # 1. Load documents (from doc_loaders.py)
            documents = load_documents(file_path, file_type)

            # 2. Create vector store (from pinecone_vec.py)
            create_vector_store(documents, document_id, bot_id)

            # 3. Log document in MongoDB
            document_data = {
                "file_name": file.filename,
                "file_type": file_type,
                "document_id": document_id,
                "bot_id": bot_id,
                "uploaded_at": datetime.now().isoformat(),
            }
            documents_collection.insert_one(document_data)
            processed_filenames.append(file.filename)

        except Exception as e:
            print(f"Error processing file {file.filename}: {e}")
            raise HTTPException(
                status_code=500, detail=f"Error processing file {file.filename}: {e}"
            )
        finally:
            if os.path.exists(file_path):
                os.remove(file_path)

    return processed_filenames


# --- Helper Function: Chat Streaming & History ---
async def _stream_llm_response(query: str):
    """
    Handles vector search, prompt generation, LLM streaming,
    and saving the conversation to history.
    """
    if not mongo_client:
        yield "Error: Database connection not available."
        return

    bot = bot_collection.find_one({"bot_id": SINGLE_BOT_ID})
    if not bot:
        yield "Error: Bot not found in database. Please restart the server."
        return

    # 1. Query vector store
    matches = query_vector_store(SINGLE_BOT_ID, query)

    if not matches:
        yield "No relevant documents found to answer that question. Can I help with something else?"
        return

    # 2. Build context and prompt
    context = "\n\n".join(
        [match.get("text", "") for match in matches]
    )  # Use .get for safety
    prompt = f"""You are a helpful assistant of {bot["bot_name"]} - {bot["bot_metadata"]}. Answer the question based on the context below:

Context:
{context}

Question: {query}

The answer should be polite and concise, always asking if the user needs further assistance. 
If the context is not sufficient, politely inform the user that that the requested information is not 
available and ask if they need help with something else and give them an idea of what they can ask about."""

    # 3. Stream the response
    response_chunks = []
    streamed_text = ""
    start_time = datetime.now()

    try:
        for chunk in llm.stream(prompt):
            # Gemini chat models stream 'AIMessageChunk' objects
            # The actual text is in the 'content' attribute
            chunk_str = str(chunk.content)  # <-- This is the only change needed

            streamed_text += chunk_str
            response_chunks.append(chunk_str)
            yield chunk_str
    except Exception as e:
        yield f"\n\nError generating response: {e}"
        return

    # 4. Save messages to history
    end_time = datetime.now()
    message_1 = {"from": "user", "message": query, "timestamp": start_time.isoformat()}
    message_2 = {
        "from": "assistant",
        "message": streamed_text,
        "timestamp": end_time.isoformat(),
    }

    messages_collection.update_one(
        {"bot_id": SINGLE_BOT_ID},
        {"$push": {"messages": {"$each": [message_1, message_2]}}},
    )


# --- API Endpoints ---


@app.post("/upload/", response_model=UploadStatus)
async def upload_files_to_bot(files: List[UploadFile] = File(...)):
    """
    Upload one or more documents to the bot's knowledge base.
    """
    if not files:
        raise HTTPException(status_code=400, detail="No files provided.")

    try:
        processed_filenames = await _process_and_upload_files(files, SINGLE_BOT_ID)
        return {
            "message": f"Successfully processed and added {len(processed_filenames)} file(s) to the knowledge base.",
            "uploaded_files": processed_filenames,
        }
    except HTTPException as e:
        raise e
    except Exception as e:
        print(f"An unexpected error occurred during upload: {e}")
        raise HTTPException(
            status_code=500, detail=f"An unexpected error occurred: {e}"
        )


@app.post("/chat/")
async def chat_with_bot(query: ChatQuery):
    """
    Send a query to the bot for a streamed response.
    """
    return StreamingResponse(_stream_llm_response(query.query), media_type="text/plain")


@app.get("/history/", response_model=ChatHistory)
async def get_chat_history():
    """
    Retrieve the full chat history for the single bot.
    """
    if not mongo_client:
        raise HTTPException(
            status_code=500, detail="Database connection not available."
        )

    document = messages_collection.find_one(
        {"bot_id": SINGLE_BOT_ID}, {"_id": 0, "messages": 1}
    )

    if not document:
        return {"messages": []}

    # Manually re-map "from" to "from_user" if needed,
    # but let's assume Pydantic can alias or the DB stores it as 'from_user'
    # For this example, let's just match the Pydantic model
    history = []
    for msg in document.get("messages", []):
        history.append(
            {
                "from_user": msg.get(
                    "from", "unknown"
                ),  # Map DB 'from' to model 'from_user'
                "message": msg.get("message"),
                "timestamp": msg.get("timestamp"),
            }
        )
    return {"messages": history}


# --- Run the Application ---
if __name__ == "__main__":
    print("Starting FastAPI server...")
    uvicorn.run(app, host="0.0.0.0", port=8000)
