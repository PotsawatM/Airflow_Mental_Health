# Uses the official Airflow image as base
# PyTorch is installed with CUDA 12.1
# GPU will be used automatically if available — falls back to CPU safely

FROM apache/airflow:2.9.0-python3.11

USER root

# Install CUDA runtime libraries
RUN apt-get update && apt-get install -y --no-install-recommends \
    wget gnupg2 ca-certificates \
    && rm -rf /var/lib/apt/lists/*

USER airflow

# Install PyTorch with CUDA 12.1 
RUN pip install --no-cache-dir \
    torch==2.2.2+cu121 \
    torchvision==0.17.2+cu121 \
    --index-url https://download.pytorch.org/whl/cu121

# Install ML deps
RUN pip install --no-cache-dir \
    evidently==0.4.30 \
    mlflow==2.12.1 \
    transformers==4.39.3 \
    nltk==3.8.1 \
    scikit-learn==1.4.2 \
    pyarrow==15.0.2 \
    psycopg2-binary==2.9.9 \
    seaborn==0.13.2

# Pre-download NLTK data
RUN python -c "import nltk; nltk.download('stopwords'); nltk.download('wordnet')"
