FROM python:3.12-slim

WORKDIR /app

RUN apt-get update && apt-get install -y \
    poppler-utils \
    tesseract-ocr \
    tesseract-ocr-fas \
    tesseract-ocr-eng \
    libmagic1 \
    libgl1 \
    libglib2.0-0 \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

# Keep the build tool on the same supported major version as pyproject.toml.
RUN pip install --no-cache-dir "poetry>=2,<3"

# Copy dependency files first for better layer caching
COPY pyproject.toml poetry.lock* ./

# Configure Poetry to not create virtual env (we're already in a container)
RUN poetry config virtualenvs.create false

# Install production/runtime dependencies only. Development and evaluation
# groups stay out of the deployable image.
RUN poetry install --without dev,evaluation --no-interaction --no-ansi --no-root

# Copy the rest of the application
COPY . .

EXPOSE 8000
CMD ["uvicorn", "src.server:app", "--host", "0.0.0.0", "--port", "8000"]
