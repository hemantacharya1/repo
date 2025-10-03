# ml_service/app/main.py

from fastapi import FastAPI, BackgroundTasks
from contextlib import asynccontextmanager
from sentence_transformers import SentenceTransformer

# We will import our ingestion function
from .ingest import run_ingestion

# --- Application State ---
state = {
    "embedding_model": None
}

# --- FastAPI Lifespan Management ---
@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Loads the ML model on startup. This is still a good pattern because
    the model will be ready in memory for the ingestion task.
    """
    print("--- ML Service API: Loading models... ---")
    state["embedding_model"] = SentenceTransformer("clip-ViT-B-32")
    print("--- ML Service API: Models loaded successfully! ---")
    yield
    state["embedding_model"] = None
    print("--- ML Service API: Shutdown complete. ---")

# --- FastAPI Application ---
api = FastAPI(lifespan=lifespan)

@api.get("/health")
async def health_check():
    """Health check endpoint for the API."""
    return {"status": "ML service is running"}

@api.post("/ingest-data")
async def ingest_data_endpoint(background_tasks: BackgroundTasks):
    """
    Triggers the data ingestion process as a background task.
    Returns an immediate response to the user.
    """
    print("--- Received request to start data ingestion. ---")
    # Add the long-running function to the background tasks
    background_tasks.add_task(run_ingestion)
    
    # Return an immediate response
    return {
        "message": "Data ingestion started in the background. Check the container logs for progress and status."
    }