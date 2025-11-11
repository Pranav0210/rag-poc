"""Main application file for the Single Bot Knowledge Base API using FastAPI."""

import os
import uuid
import re
from typing import List, Dict, Any, Optional
from datetime import datetime

import uvicorn
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import pymongo
from dotenv import load_dotenv
from langchain_openai import OpenAI
from twilio_notifier import twilio_notifier_instance

# --- Assumed External Imports ---
# These files MUST exist in the same directory
try:
    from doc_loaders import load_documents
    from vectorization import create_vector_store, query_vector_store
except ImportError:
    print("="*50)
    print("ERROR: Could not import 'doc_loaders.py' or 'pinecone_vec.py'.")
    print("Please make sure these files exist and contain the required functions.")
    print("="*50)
    exit()
# ----------------------------------

load_dotenv()

# --- Configuration ---
MONGO_URI = os.getenv("MONGO_URI")
FRONTEND_URL = os.getenv("FRONTEND_URL", "http://localhost:8080")
UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# --- Single Bot Configuration ---
SINGLE_BOT_ID = "main_knowledge_base_bot_v1"
SINGLE_BOT_NAME = "Main Knowledge Bot"
SINGLE_BOT_METADATA = "A unified knowledge base assistant."


# --- Conversation States (Updated for Demo Script) ---
CONVO_STATE_IDLE = "IDLE"
CONVO_STATE_AWAITING_GREETING = "AWAITING_GREETING"
CONVO_STATE_AWAITING_WORK_TYPE = "AWAITING_WORK_TYPE"
CONVO_STATE_AWAITING_EQUIPMENT_TYPE = "AWAITING_EQUIPMENT_TYPE"
CONVO_STATE_AWAITING_SETUP_TYPE = "AWAITING_SETUP_TYPE"
CONVO_STATE_AWAITING_CONTACT_METHOD = "AWAITING_CONTACT_METHOD"
CONVO_STATE_AWAITING_EMAIL = "AWAITING_EMAIL"

# --- Database & LLM Setup ---
try:
    mongo_client = pymongo.MongoClient(MONGO_URI)
    db = mongo_client["rag_db"]
    documents_collection = db["documents"]
    bot_collection = db["bots"]
    messages_collection = db["messages"]
    conversation_state_collection = db["conversation_state"]
    mongo_client.server_info()
    print("MongoDB connection successful.")
except Exception as e:
    print(f"Error connecting to MongoDB: {e}")
    mongo_client = None 

# Check for essential API keys
if not os.getenv("OPENAI_API_KEY"):
    print("WARNING: OPENAI_API_KEY not found in .env file.")

llm = OpenAI()

# --- FastAPI App Initialization ---
app = FastAPI(
    title="Single Bot Knowledge Base API",
    description="API to manage and chat with a single, unified knowledge bot.",
)


app.add_middleware(
    CORSMiddleware,
    allow_origins=[FRONTEND_URL],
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
        raise HTTPException(status_code=500, detail="Database connection not available.")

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
                "uploaded_at": datetime.now().isoformat()
            }
            documents_collection.insert_one(document_data)
            processed_filenames.append(file.filename)

        except Exception as e:
            print(f"Error processing file {file.filename}: {e}")
            raise HTTPException(status_code=500, detail=f"Error processing file {file.filename}: {e}")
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
    context = "\n\n".join([match.get("text", "") for match in matches]) # Use .get for safety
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
            chunk_str = str(chunk)
            streamed_text += chunk_str
            response_chunks.append(chunk_str)
            yield chunk_str
    except Exception as e:
        print(f"Error during LLM stream: {e}")
        yield f"Error generating response: {e}"
        return

    # 4. Save messages to history
    end_time = datetime.now()
    message_1 = {"from": "user", "message": query, "timestamp": start_time.isoformat()}
    message_2 = {"from": "assistant", "message": streamed_text, "timestamp": end_time.isoformat()}

    messages_collection.update_one(
        {"bot_id": SINGLE_BOT_ID},
        {"$push": {"messages": {"$each": [message_1, message_2]}}},
    )


# --- Helper Function: Get/Set State (Modified) ---
def get_conversation_state(bot_id: str) -> Dict[str, Any]:
    """Retrieves the current conversation state for the bot."""
    if not mongo_client:
        return {"state": CONVO_STATE_IDLE, "product_of_interest": None}
    
    state_doc = conversation_state_collection.find_one({"bot_id": bot_id})
    if not state_doc:
        # Create initial state if missing
        conversation_state_collection.insert_one({
            "bot_id": bot_id,
            "state": CONVO_STATE_IDLE,
            "product_of_interest": None,
            "updated_at": datetime.now().isoformat()
        })
        return {"state": CONVO_STATE_IDLE, "product_of_interest": None}
    
    return {"state": state_doc.get("state", CONVO_STATE_IDLE),
            "product_of_interest": state_doc.get("product_of_interest")}

def update_conversation_state(bot_id: str, new_state: str, product_of_interest: Optional[str] = Ellipsis):
    """Updates the conversation state for the bot."""
    if not mongo_client:
        print("Cannot update state: MongoDB not connected.")
        return
    
    update_fields = {
        "state": new_state,
        "updated_at": datetime.now().isoformat()
    }
    
    # Only update product_of_interest if a value is provided (even None)
    # Ellipsis means "do not change"
    if product_of_interest is not Ellipsis:
       update_fields["product_of_interest"] = product_of_interest

    conversation_state_collection.update_one(
        {"bot_id": bot_id},
        {"$set": update_fields},
        upsert=True
    )
    print(f"Updated state to {new_state}, Product: {product_of_interest if product_of_interest is not Ellipsis else 'unchanged'}")

# --- Add this new helper function to parse email ---
def parse_email(text: str) -> Optional[str]:
    """Extracts the first email address found in a string."""
    # This is a simple regex for finding an email
    match = re.search(r'[\w\.-]+@[\w\.-]+\.\w+', text)
    if match:
        return match.group(0)
    return None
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
            "uploaded_files": processed_filenames
        }
    except HTTPException as e:
        raise e
    except Exception as e:
        print(f"An unexpected error occurred during upload: {e}")
        raise HTTPException(status_code=500, detail=f"An unexpected error occurred: {e}")

@app.post("/chat/")
async def chat_with_bot(query_data: ChatQuery):
    """
    Handles user queries based on the demo script flow.
    ALL responses are wrapped as StreamingResponse for a consistent frontend.
    """
    user_query = query_data.query
    bot_id = SINGLE_BOT_ID
    # save_message(bot_id, "user", user_query) # Log user message

    current_convo_state = get_conversation_state(bot_id)
    state = current_convo_state["state"]
    product_of_interest = current_convo_state["product_of_interest"]
    
    normalized_query = user_query.lower().strip()

    # --- State Machine for Demo Script ---

    #
    # STATE 1: AWAITING GREETING (User's first message)
    #
    if state == CONVO_STATE_AWAITING_GREETING:
        if "buy" in normalized_query:
            # Wrap hard-coded reply in a simple async generator
            async def stream_reply():
                reply = "Great! What type of work are you doing? (e.g., land surveying, construction, machine control, drone mapping, or 3D scanning)"
                update_conversation_state(bot_id, CONVO_STATE_AWAITING_WORK_TYPE, product_of_interest="Purchase")
                # save_message(bot_id, "assistant", reply)
                yield reply
            return StreamingResponse(stream_reply(), media_type="text/plain")
        
        elif "rent" in normalized_query:
            # (RAG QUERY) This is already a stream, but we add a follow-up
            async def stream_and_follow_up():
                async for chunk in _stream_llm_response("What equipment can I rent?"):
                    yield chunk
                
                follow_up = "\n\nI can get you in touch with our rental team. Would you like a quote for a specific product?"
                yield follow_up
                
                update_conversation_state(bot_id, CONVO_STATE_IDLE, product_of_interest="Rental")
                # save_message(bot_id, "assistant", "[RAG response about rentals] " + follow_up)
            return StreamingResponse(stream_and_follow_up(), media_type="text/plain")
        
        else: # "learn" or anything else
            # Wrap hard-coded reply
            async def stream_reply():
                reply = "Happy to help! What product or service are you interested in learning about?"
                update_conversation_state(bot_id, CONVO_STATE_IDLE, product_of_interest=None)
                # save_message(bot_id, "assistant", reply)
                yield reply
            return StreamingResponse(stream_reply(), media_type="text/plain")

    #
    # STATE 2: AWAITING WORK TYPE (Response to "What type of work?")
    #
    elif state == CONVO_STATE_AWAITING_WORK_TYPE:
        if "construction" in normalized_query:
            # (RAG QUERY) Stream RAG answer + hard-coded follow-up
            async def stream_and_follow_up():
                rag_query = f"What products are used for {normalized_query}?"
                async for chunk in _stream_llm_response(rag_query):
                    yield chunk
                
                follow_up = "\n\nWould you like to work with handheld positioning (RTK) or automated equipment guidance?"
                yield follow_up

                update_conversation_state(bot_id, CONVO_STATE_AWAITING_EQUIPMENT_TYPE, product_of_interest="Construction Layout")
                # save_message(bot_id, "assistant", f"[RAG response for {rag_query}] " + follow_up)
            return StreamingResponse(stream_and_follow_up(), media_type="text/plain")
        
        else: # Any other work type (e.g., "land surveying")
            # (RAG QUERY) Just do a standard RAG response and reset
            async def stream_and_reset():
                async for chunk in _stream_llm_response(f"What products are for {normalized_query}?"):
                    yield chunk
                update_conversation_state(bot_id, CONVO_STATE_IDLE, product_of_interest=None)
            return StreamingResponse(stream_and_reset(), media_type="text/plain")

    #
    # STATE 3: AWAITING EQUIPMENT TYPE (Response to "handheld or automated?")
    #
    elif state == CONVO_STATE_AWAITING_EQUIPMENT_TYPE:
        if "automated" in normalized_query:
            # (RAG QUERY) Stream info on 3D Machine Control + follow-up
            async def stream_and_follow_up():
                rag_query = "What is 3D Machine Control?"
                async for chunk in _stream_llm_response(rag_query):
                    yield chunk
                
                follow_up = "\n\nWe carry Carlson and Topcon-compatible systems. Do you already have compatible sensors or need a full turnkey setup?"
                yield follow_up
                
                update_conversation_state(bot_id, CONVO_STATE_AWAITING_SETUP_TYPE, product_of_interest="3D Machine Control")
                # save_message(bot_id, "assistant", f"[RAG response for {rag_query}] " + follow_up)
            return StreamingResponse(stream_and_follow_up(), media_type="text/plain")
        
        else: # "handheld" or anything else
            # (RAG QUERY) Just give them info on RTK and reset
            async def stream_and_reset():
                async for chunk in _stream_llm_response("What is GPS RTK?"):
                    yield chunk
                update_conversation_state(bot_id, CONVO_STATE_IDLE, product_of_interest=None)
            return StreamingResponse(stream_and_reset(), media_type="text/plain")

    #
    # STATE 4: AWAITING SETUP TYPE (Response to "full setup?")
    #
    elif state == CONVO_STATE_AWAITING_SETUP_TYPE:
        if "full setup" in normalized_query:
            async def stream_reply():
                reply = "Got it — thank you! I’ll forward this information to our Machine Control team. You’ll get a follow-up quote and equipment recommendation shortly.\n\nWould you like to receive it by email or a call?"
                update_conversation_state(bot_id, CONVO_STATE_AWAITING_CONTACT_METHOD, product_of_interest="3D Machine Control (Full Setup)")
                # save_message(bot_id, "assistant", reply)
                yield reply
            return StreamingResponse(stream_reply(), media_type="text/plain")
        
        else: # "sensors only" or other
            async def stream_reply():
                reply = "Okay, noted. I'll have our team reach out. Would you like to receive follow-up by email or a call?"
                update_conversation_state(bot_id, CONVO_STATE_AWAITING_CONTACT_METHOD, product_of_interest="3D Machine Control (Sensors Only)")
                # save_message(bot_id, "assistant", reply)
                yield reply
            return StreamingResponse(stream_reply(), media_type="text/plain")

    #
    # STATE 5: AWAITING CONTACT METHOD (Response to "email or call?")
    #
    elif state == CONVO_STATE_AWAITING_CONTACT_METHOD:
        if "email" in normalized_query:
            async def stream_reply():
                reply = "Email is good. What email address should we send the quote to?"
                update_conversation_state(bot_id, CONVO_STATE_AWAITING_EMAIL, product_of_interest=product_of_interest)
                # save_message(bot_id, "assistant", reply)
                yield reply
            return StreamingResponse(stream_reply(), media_type="text/plain")
        
        else: # "call" or other
            async def stream_reply():
                reply = "Okay, sounds good. What's the best name and phone number to reach you at?"
                update_conversation_state(bot_id, CONVO_STATE_AWAITING_EMAIL, product_of_interest=product_of_interest)
                # save_message(bot_id, "assistant", reply)
                yield reply
            return StreamingResponse(stream_reply(), media_type="text/plain")

    #
    # STATE 6: AWAITING EMAIL (Response with contact info)
    #
    elif state == CONVO_STATE_AWAITING_EMAIL:
        async def stream_reply():
            contact_info = user_query
            email = parse_email(contact_info)
            contact_detail = email if email else contact_info
            
            # --- BE: SMS is sent to Sales Agent ---
            success = twilio_notifier_instance.send_sales_lead_sms(
                customer_name=f"New Lead ({contact_detail})",
                customer_phone=contact_detail, # SMS body will contain the email/phone
                product_query=f"New quote needed for {product_of_interest or 'Product Interest Not Specified'}"
            )
            
            if success:
                reply = "Thank you! I've forwarded your request to our team. They will be in touch with a quote shortly. Thank you for choosing Horizon Measurements. Is there anything else I can help you with today?"
            else:
                reply = "Thank you. I've noted your request. Is there anything else I can help you with today?"

            update_conversation_state(bot_id, CONVO_STATE_AWAITING_GREETING, product_of_interest=None) # Reset
            # save_message(bot_id, "assistant", reply)
            yield reply
        return StreamingResponse(stream_reply(), media_type="text/plain")

    #
    # FALLBACK: If state is unknown or user is in IDLE state (e.g., after a reset)
    #
    else:
        # Default to a standard RAG query
        async def stream_and_reset():
            async for chunk in _stream_llm_response(user_query):
                yield chunk
            # Keep state as IDLE
            update_conversation_state(bot_id, CONVO_STATE_IDLE, product_of_interest=None)
        return StreamingResponse(stream_and_reset(), media_type="text/plain")

@app.get("/history/", response_model=ChatHistory)
async def get_chat_history():
    """
    Retrieve the full chat history for the single bot.
    """
    if not mongo_client:
        raise HTTPException(status_code=500, detail="Database connection not available.")

    document = messages_collection.find_one(
        {"bot_id": SINGLE_BOT_ID},
        {"_id": 0, "messages": 1}
    )
 
    if not document:
        return {"messages": []}

    # Manually re-map "from" to "from_user" if needed, 
    # but let's assume Pydantic can alias or the DB stores it as 'from_user'
    # For this example, let's just match the Pydantic model
    history = []
    for msg in document.get("messages", []):
        history.append({
            "from_user": msg.get("from", "unknown"), # Map DB 'from' to model 'from_user'
            "message": msg.get("message"),
            "timestamp": msg.get("timestamp")
        })
    return {"messages": history}


# --- Run the Application ---
if __name__ == "__main__":
    print("Starting FastAPI server...")
    uvicorn.run(app, host="0.0.0.0", port=8000)
