# Stage 1: Build dependencies
FROM python:3.10-slim AS builder

WORKDIR /build

COPY requirements.txt .

# Install build dependencies if any are needed (e.g. compiling C extensions)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Install python dependencies to the user directory
RUN pip install --no-cache-dir --user -r requirements.txt

# Stage 2: Final runtime image
FROM python:3.10-slim AS runner

WORKDIR /app

# Copy installed dependencies from builder
COPY --from=builder /root/.local /root/.local
COPY --from=builder /build/requirements.txt ./requirements.txt

# Make sure path includes the local bin directory for uvicorn etc.
ENV PATH=/root/.local/bin:$PATH

# Copy model artifacts and code
COPY models/ ./models/
COPY app/ ./app/

# Expose port 8000
EXPOSE 8000

# Set default env variables
ENV MODEL_PATH=models/attrition_model.joblib
ENV PREPROCESSOR_PATH=models/preprocessor.joblib
ENV PYTHONUNBUFFERED=1

# Run Uvicorn
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
