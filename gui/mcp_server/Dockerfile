# Use official Python 3.13 slim image
FROM python:3.13-slim

# Set a working directory
WORKDIR /app

# Install build dependencies and cleanup to keep image small
RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*

# Install the locked dependencies (generated from requirements.in)
COPY requirements.txt /app/
RUN pip install --no-cache-dir -r requirements.txt

# Copy application files
COPY workflow_mcp.py /app/

# Default command
CMD ["python", "./workflow_mcp.py"]

