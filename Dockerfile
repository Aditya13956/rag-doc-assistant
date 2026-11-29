FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY src ./src
ENV RAG_MODE=hybrid RAG_EMBEDDER=ollama:nomic-embed-text OLLAMA_HOST=http://ollama:11434 RAG_LLM=llama3.2:3b
EXPOSE 8000
CMD ["uvicorn", "rag.api:app", "--app-dir", "src", "--host", "0.0.0.0", "--port", "8000"]
