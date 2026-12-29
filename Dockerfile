FROM python:3.11-slim

WORKDIR /app

# Setup non-root user (Hugging Face Spaces UID 1000 standard)
RUN useradd -m -u 1000 user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    OPENBLAS_NUM_THREADS=1 \
    OMP_NUM_THREADS=1

# Install dependencies
COPY --chown=user requirements.txt /app/requirements.txt
ARG WITH_CALF=0
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt && \
    if [ "$WITH_CALF" = 1 ]; then pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu; fi

# Copy source code and assets
COPY --chown=user . /app

# Create runtime directories and grant ownership
RUN mkdir -p /app/datasets/custom /app/ssl && \
    chown user:user /app/datasets/custom /app/ssl

USER user


# Default port
EXPOSE 7860
EXPOSE 10000

CMD ["sh", "-c", "uvicorn server:app --host 0.0.0.0 --port ${PORT:-7860}"]

