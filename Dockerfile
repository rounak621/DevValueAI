# Base Image
FROM python:3.9-slim

# Working Directory
WORKDIR /app

# Install system dependencies (if any needed for scipy/numpy on slim)
# RUN apt-get update && apt-get install -y build-essential

# Copy dependencies first to leverage cache
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy Project Files
COPY . .

# Expose Streamlit Port
EXPOSE 8501

# Run the application
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
