FROM python:3.10-slim

WORKDIR /app

# Install system dependencies if required
RUN apt-get update && apt-get install -y \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements
COPY requirements.txt .

# Install python dependencies
RUN pip3 install --no-cache-dir -r requirements.txt

# Copy all files into container
COPY . .

# Expose Hugging Face default port
EXPOSE 7860

# Make start script executable
RUN chmod +x start.sh

# Start both bot and streamlit
CMD ["./start.sh"]
