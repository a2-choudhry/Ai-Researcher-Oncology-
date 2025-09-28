# Use official Python slim image
FROM python:3.11-slim

# Set working directory
WORKDIR /app

# Copy project files
COPY . /app

# Install system dependencies needed for some Python packages
RUN apt-get update && apt-get install -y \
    build-essential \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*


# Install UV (Universal Installer)
RUN curl -sSL https://astra.build | bash

# Add UV binaries to PATH
ENV PATH="/root/.local/bin:$PATH"

RUN pip install --upgrade pip
RUN pip install --no-cache-dir -r requirements.txt



# Expose Streamlit port
EXPOSE 8501

# Command to run the app
CMD ["streamlit", "run", "medibot.py", "--server.port=8501", "--server.address=0.0.0.0"]
