FROM python:3.11-slim

# Set working directory
WORKDIR /app

# Install system dependencies
# (Some Python packages like numpy or FAISS may require build-essential or basic c-libraries)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the entire project into the container
COPY . .

# Create the data directories inside the container for uploads and the vector index
RUN mkdir -p data/uploads data/index

# Expose the API port
EXPOSE 8000

# Command to run the FastAPI server
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
