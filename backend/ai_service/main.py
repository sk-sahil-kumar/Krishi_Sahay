import io
import json
from pathlib import Path

import torch
from torch import nn
from torchvision import models, transforms
from PIL import Image, UnidentifiedImageError

from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware


# ---------------------------------
# Paths and AI Model Configuration
# ---------------------------------

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"

MODEL_PATH = MODEL_DIR / "best_densenet.pth"
CLASSES_PATH = MODEL_DIR / "classes.json"

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# ---------------------------------
# Load Classes
# ---------------------------------

with open(CLASSES_PATH, "r", encoding="utf-8") as f:
    CLASSES = json.load(f)

# ---------------------------------
# Load Trained DenseNet121 Model
# ---------------------------------

model = models.densenet121(weights=None)

model.classifier = nn.Linear(
    model.classifier.in_features,
    len(CLASSES)
)

checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE
)

state_dict = checkpoint.get(
    "model_state_dict",
    checkpoint.get("state_dict", checkpoint)
) if isinstance(checkpoint, dict) else checkpoint

model.load_state_dict(state_dict)

model.to(DEVICE)
model.eval()

print("AI Model Loaded Successfully")
print("Device:", DEVICE)
print("Classes:", CLASSES)

# ---------------------------------
# Image Preprocessing
# ---------------------------------

transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(
        (0.485, 0.456, 0.406),
        (0.229, 0.224, 0.225)
    )
])

# ---------------------------------
# Treatment Information
# ---------------------------------

TREATMENT_LIBRARY = {
    "Bacterial Blight": {
        "treatment": (
            "Remove severely affected plant parts where appropriate. "
            "Consult a local agricultural expert for a suitable management plan."
        ),
        "prevention": (
            "Use healthy seeds, maintain field sanitation, "
            "and avoid unnecessary leaf wetness."
        ),
        "recommendations": [
            "Use disease-free planting material",
            "Monitor plants regularly",
            "Maintain field sanitation"
        ]
    },

    "Curl Virus": {
        "treatment": (
            "There is no direct cure for virus-infected plants. "
            "Seek local agricultural advice about affected plants and whitefly control."
        ),
        "prevention": (
            "Monitor whiteflies, control weeds, and use locally recommended resistant varieties."
        ),
        "recommendations": [
            "Monitor whitefly populations",
            "Remove alternate weed hosts",
            "Use healthy planting material"
        ]
    },

    "Fusarium Wilt": {
        "treatment": (
            "There is no reliable cure for severely infected plants. "
            "Consult an agricultural expert about field management."
        ),
        "prevention": (
            "Use resistant varieties, clean planting material, "
            "and suitable crop rotation."
        ),
        "recommendations": [
            "Use resistant cotton varieties",
            "Practice crop rotation",
            "Clean tools and field equipment"
        ]
    },

    "Healthy": {
        "treatment": (
            "No disease treatment indicated by this model. "
            "Continue normal crop care."
        ),
        "prevention": (
            "Maintain balanced nutrition, irrigation, and regular crop monitoring."
        ),
        "recommendations": [
            "Monitor crop health regularly",
            "Maintain proper irrigation",
            "Use balanced nutrients"
        ]
    }
}

# ---------------------------------
# FastAPI Application
# ---------------------------------

app = FastAPI(
    title="AI Cotton Disease Detection",
    version="2.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------
# Prediction Function
# ---------------------------------

def predict_disease(image: Image.Image):

    image_tensor = transform(
        image.convert("RGB")
    ).unsqueeze(0).to(DEVICE)

    with torch.inference_mode():
        outputs = model(image_tensor)
        probabilities = torch.softmax(outputs, dim=1)[0]

    predicted_index = int(torch.argmax(probabilities).item())

    disease = CLASSES[predicted_index]
    confidence = float(probabilities[predicted_index].item())

    return disease, confidence


# ---------------------------------
# Prediction API
# ---------------------------------

@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    try:
        if not file.content_type or not file.content_type.startswith("image/"):
            return JSONResponse(
                status_code=400,
                content={"message": "Please upload a valid image"}
            )

        image_bytes = await file.read()

        if not image_bytes:
            return JSONResponse(
                status_code=400,
                content={"message": "Uploaded image is empty"}
            )

        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

        disease, confidence = predict_disease(image)

        treatment_info = TREATMENT_LIBRARY.get(
            disease,
            {
                "treatment": "Consult an agricultural expert.",
                "prevention": "Monitor the crop regularly.",
                "recommendations": ["Seek local agricultural advice"]
            }
        )

        return {
            "crop_type": "Cotton",
            "disease": disease,
            "confidence": round(confidence, 4),
            "description": (
                f"Model prediction: {disease} "
                f"on Cotton with {confidence * 100:.2f}% confidence."
            ),
            "treatment": treatment_info["treatment"],
            "prevention": treatment_info["prevention"],
            "recommendations": treatment_info["recommendations"]
        }

    except UnidentifiedImageError:
        return JSONResponse(
            status_code=400,
            content={"message": "Invalid image file"}
        )

    except Exception as e:
        print("Prediction Error:", str(e))

        return JSONResponse(
            status_code=500,
            content={"message": "AI prediction failed"}
        )


# ---------------------------------
# Health API
# ---------------------------------

@app.get("/health")
async def health():

    return {
        "status": "ok",
        "service": "AI Cotton Disease Detection",
        "model": "DenseNet121",
        "device": str(DEVICE),
        "classes": CLASSES
    }


# ---------------------------------
# Start Server
# ---------------------------------

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8001
    )