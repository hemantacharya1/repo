# ml_service/Dockerfile

FROM python:3.10-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the entire ml_service directory into the container
# This includes both the 'app' folder and our new 'ingest.py'
COPY ./app /app/app

# The default command to run the API server
CMD ["uvicorn", "app.main:api", "--host", "0.0.0.0", "--port", "8000"]