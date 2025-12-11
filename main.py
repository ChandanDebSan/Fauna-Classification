from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from model_loader import ModelManager
from PIL import Image
import io
import uvicorn

app = FastAPI(title="Fauna Classification API")

# 1. Enable CORS 
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 2. Initialize the Model Manager
manager = ModelManager()

@app.get("/")
def health_check():
    return {"status": "running", "gpu_available": manager.device == "cuda"}

@app.post("/predict")
async def predict_endpoint(
    file: UploadFile = File(...),
    task: str = Form(...),       
    model_name: str = Form(...)  
):
    # Validate Image
    if file.content_type not in ["image/jpeg", "image/png", "image/jpg"]:
        raise HTTPException(status_code=400, detail="Invalid file type. Please upload a JPEG or PNG.")

    try:
        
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



@app.post("/predict_all")
async def predict_all(
    file: UploadFile = File(...),
    species_model: str = Form(...),
    conservation_model: str = Form(...),
    type_model: str = Form(...)
):
 
    image_data = await file.read()
    image = Image.open(io.BytesIO(image_data)).convert("RGB")
    
    
    species_result = manager.predict(image,  "species", species_model,)
    conservation_result = manager.predict(image, "conservation", conservation_model)
    type_result = manager.predict(image,  "type", type_model)

    return {
        "species": species_result,
        "conservation": conservation_result,
        "type": type_result
    }

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)