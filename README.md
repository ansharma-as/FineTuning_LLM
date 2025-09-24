# Gemma Organizational Support API

Fine-tuned Gemma-3-270m model for organizational support queries with FastAPI backend.

## Setup

1. **Install dependencies:**
```bash
pip install -r requirements.txt
```

2. **Make sure you have the fine-tuned model:**
   - Complete the training in `gemma_3_270m_fine_tuning.ipynb`
   - Ensure `./gemma-org-support-final/` directory exists with your trained model

## Running the API

1. **Start the FastAPI server:**
```bash
python main.py
```

Or using uvicorn directly:
```bash
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

2. **Test the API:**
```bash
python test_api.py
```

## API Endpoints

### `GET /`
Health check endpoint
```bash
curl http://localhost:8000/
```

### `GET /health`
Detailed health check
```bash
curl http://localhost:8000/health
```

### `POST /predict`
Generate response for a single query
```bash
curl -X POST "http://localhost:8000/predict" \
     -H "Content-Type: application/json" \
     -d '{
       "query": "How do I request time off?",
       "max_length": 200,
       "temperature": 0.7
     }'
```

### `POST /batch_predict`
Generate responses for multiple queries
```bash
curl -X POST "http://localhost:8000/batch_predict" \
     -H "Content-Type: application/json" \
     -d '{
       "queries": ["How do I request time off?", "What are office hours?"],
       "max_length": 200,
       "temperature": 0.7
     }'
```

## Request/Response Format

**QueryRequest:**
```json
{
  "query": "string",
  "max_length": 200,
  "temperature": 0.7
}
```

**QueryResponse:**
```json
{
  "response": "Generated response text",
  "query": "Original query"
}
```

## Interactive API Documentation

Once the server is running, visit:
- **Swagger UI:** http://localhost:8000/docs
- **ReDoc:** http://localhost:8000/redoc

## Model Information

- **Base Model:** google/gemma-3-270m
- **Fine-tuning:** LoRA adaptation for organizational support
- **Device Support:** MPS (Apple Silicon), CUDA, CPU
- **Framework:** PyTorch + Transformers + PEFT

## Fine-Tuning

Use the `gemma_3_270m_fine_tuning.ipynb` notebook to train your model on organizational support data.