# api_service/app/main.py

from fastapi import FastAPI, HTTPException
import httpx
import os

# Initialize the FastAPI app
app = FastAPI()

# Get the ML service URL from an environment variable for flexibility
ML_SERVICE_URL = os.getenv("ML_SERVICE_URL", "http://localhost:8002")

@app.get("/health")
async def health_check():
    """
    Health check endpoint for the API service.
    It also checks the health of the downstream ML service.
    """
    try:
        # Use httpx for async requests
        async with httpx.AsyncClient() as client:
            # The service name 'ml_service' is resolved by Docker's internal DNS
            response = await client.get(f"{ML_SERVICE_URL}/health")
            
            # Raise an exception if the ML service returns an error status
            response.raise_for_status()
            
            ml_service_status = response.json()
    
    except httpx.RequestError as e:
        # Handle cases where the ML service is unreachable
        raise HTTPException(
            status_code=503, 
            detail=f"ML service is unavailable: {e}"
        )
    except Exception as e:
        # Handle other unexpected errors
        raise HTTPException(
            status_code=500,
            detail=f"An unexpected error occurred: {e}"
        )

    return {
        "status": "API service is running",
        "ml_service_status": ml_service_status
    }