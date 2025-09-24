from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
import os
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Gemma Organizational Support API",
    description="Fine-tuned Gemma-3-270m model for organizational support queries",
    version="1.0.0"
)

# Global variables for model and tokenizer
model = None
tokenizer = None
device = None

class QueryRequest(BaseModel):
    query: str
    max_length: int = 200
    temperature: float = 0.7

class QueryResponse(BaseModel):
    response: str
    query: str

def setup_device():
    """Setup the appropriate device for inference"""
    global device

    if torch.backends.mps.is_available():
        device = torch.device("mps")
        logger.info("Using MPS (Apple Silicon GPU)")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
        logger.info("Using CUDA GPU")
    else:
        device = torch.device("cpu")
        logger.info("Using CPU")

    return device

def load_model():
    """Load the fine-tuned model and tokenizer"""
    global model, tokenizer, device

    try:
        # Model paths
        base_model_name = "google/gemma-3-270m"
        adapter_path = "./gemma-org-support-final"

        # Check if adapter exists
        if not os.path.exists(adapter_path):
            raise FileNotFoundError(f"Fine-tuned model not found at {adapter_path}")

        logger.info("Loading tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained(adapter_path)

        logger.info("Loading base model...")
        base_model = AutoModelForCausalLM.from_pretrained(
            base_model_name,
            torch_dtype=torch.float32,
            trust_remote_code=True,
            low_cpu_mem_usage=True
        )

        logger.info("Loading LoRA adapter...")
        model = PeftModel.from_pretrained(base_model, adapter_path)

        # Move to device
        model = model.to(device)
        model.eval()  # Set to evaluation mode

        logger.info("Model loaded successfully!")
        return True

    except Exception as e:
        logger.error(f"Error loading model: {e}")
        return False

def generate_response(query: str, max_length: int = 200, temperature: float = 0.7) -> str:
    """Generate response using the fine-tuned model"""
    global model, tokenizer, device

    try:
        # Format the prompt
        formatted_prompt = f"<bos><start_of_turn>user\n{query}<end_of_turn>\n<start_of_turn>model\n"

        # Tokenize
        inputs = tokenizer(formatted_prompt, return_tensors="pt").to(device)

        # Generate
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_length,
                temperature=temperature,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id,
                repetition_penalty=1.1,
                top_p=0.9
            )

        # Decode response
        response = tokenizer.decode(outputs[0], skip_special_tokens=False)

        # Extract only the model's response
        model_response = response.split("<start_of_turn>model\n")[-1].split("<end_of_turn>")[0].strip()

        return model_response

    except Exception as e:
        logger.error(f"Error generating response: {e}")
        raise HTTPException(status_code=500, detail=f"Error generating response: {str(e)}")

@app.on_event("startup")
async def startup_event():
    """Initialize the model when the app starts"""
    logger.info("Starting up the application...")

    # Setup device
    setup_device()

    # Load model
    success = load_model()
    if not success:
        logger.error("Failed to load model during startup")
        raise RuntimeError("Failed to load model")

@app.get("/")
async def root():
    """Health check endpoint"""
    return {
        "message": "Gemma Organizational Support API is running",
        "status": "healthy",
        "device": str(device),
        "model_loaded": model is not None
    }

@app.get("/health")
async def health_check():
    """Detailed health check"""
    return {
        "status": "healthy",
        "device": str(device),
        "model_loaded": model is not None,
        "tokenizer_loaded": tokenizer is not None
    }

@app.post("/predict", response_model=QueryResponse)
async def predict(request: QueryRequest):
    """
    Generate a response for an organizational support query

    Args:
        request: QueryRequest containing the query and optional parameters

    Returns:
        QueryResponse with the generated response
    """
    if model is None or tokenizer is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    if not request.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")

    try:
        logger.info(f"Processing query: {request.query[:50]}...")

        # Generate response
        response = generate_response(
            query=request.query,
            max_length=request.max_length,
            temperature=request.temperature
        )

        logger.info("Response generated successfully")

        return QueryResponse(
            response=response,
            query=request.query
        )

    except Exception as e:
        logger.error(f"Error in predict endpoint: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/batch_predict")
async def batch_predict(queries: list[str], max_length: int = 200, temperature: float = 0.7):
    """
    Generate responses for multiple queries

    Args:
        queries: List of query strings
        max_length: Maximum length of generated responses
        temperature: Temperature for generation

    Returns:
        List of responses
    """
    if model is None or tokenizer is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    if not queries:
        raise HTTPException(status_code=400, detail="Queries list cannot be empty")

    try:
        responses = []
        for query in queries:
            if query.strip():
                response = generate_response(query, max_length, temperature)
                responses.append({
                    "query": query,
                    "response": response
                })

        return {"responses": responses}

    except Exception as e:
        logger.error(f"Error in batch_predict endpoint: {e}")
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
