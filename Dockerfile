FROM python:3.12.3-slim

WORKDIR /app

# Install system dependencies required by LightGBM.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY pyproject.toml .
COPY src ./src
COPY config ./config

# Copy existing data to avoid downloading it during testing. REMOVE FOR PROJECT.
COPY data ./data

RUN pip install --no-cache-dir --no-deps .

RUN cr-train

ARG MODEL_VERSION=dev
ENV MODEL_VERSION=${MODEL_VERSION}

EXPOSE 8888

CMD ["uvicorn", "credit_risk.api:app", "--host", "0.0.0.0", "--port", "8888"]