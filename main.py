from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from model_loader import ModelManager
from PIL import Image
import io
import uvicorn

app = FastAPI(title="Fauna Classification API")

# 1. Enable CORS (So your React Frontend can talk to this Backend)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify ["http://localhost:3000"]
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 2. Initialize the Model Manager (Global Singleton)
manager = ModelManager()

@app.get("/")
def health_check():
    return {"status": "running", "gpu_available": manager.device == "cuda"}

@app.post("/predict")
async def predict_endpoint(
    file: UploadFile = File(...),
    task: str = Form(...),       # "species", "conservation", or "type"
    model_name: str = Form(...)  # e.g., "ViT Transformer", "ResNet50"
):
    # Validate Image
    if file.content_type not in ["image/jpeg", "image/png", "image/jpg"]:
        raise HTTPException(status_code=400, detail="Invalid file type. Please upload a JPEG or PNG.")

    try:
        # Read Bytes -> PIL Image
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")
        
        # Run Inference
        result = manager.predict(image, task, model_name)
        
        # Handle Errors from Logic Layer
        if "error" in result:
            raise HTTPException(status_code=500, detail=result["error"])
            
        return result

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    # Run with: python main.py
    uvicorn.run(app, host="0.0.0.0", port=8000)