from fastapi import FastAPI, File, UploadFile
import uvicorn
import torch
import torch.nn as nn
import torchvision.models as models
from torchvision import transforms
from PIL import Image
import io

app = FastAPI(title="7-Class Plant Disease Detection API")

# 1. Expanded Knowledge Base for 7 Plant Conditions
DISEASE_INFO = {
    "early_blight": {
        "disease_name": "Early Blight (Fungal Infection)",
        "cause": "Caused by the fungus Alternaria solani. It thrives in warm, humid weather and spreads via splashing water and wind.",
        "symptoms": "Concentric dark spots ('target-shaped rings') appearing first on older lower foliage, causing leaves to yellow and drop.",
        "remedy": "Prune infected lower leaves immediately to stop upward spread. Avoid overhead watering. Apply chlorothalonil or copper-based fungicides if severe."
    },
    "late_blight": {
        "disease_name": "Late Blight (Oomycete Infection)",
        "cause": "Caused by Phytophthora infestans. It spreads rapidly in cool, wet, rainy conditions and can destroy entire crops in days.",
        "symptoms": "Large, irregular water-soaked dark lesions on leaves and stems, often with a white fuzzy mold growing on the undersides in humid weather.",
        "remedy": "Destroy and discard infected plants completely (do not compost). Ensure excellent air circulation between plants. Apply preventative fungicides during damp weather."
    },
    "leaf_rust": {
        "disease_name": "Leaf Rust (Fungal Infection)",
        "cause": "Caused by fungi from the order Pucciniales. Spores are easily carried long distances by wind gusts.",
        "symptoms": "Small, powdery orange, yellow, or rust-colored pustules/spots breaking open on the undersides of leaves.",
        "remedy": "Wipe or clip off heavily infected leaves. Dust foliage lightly with sulfur powder or apply organic neem oil. Clear dropped leaf debris from the soil base."
    },
    "powdery_mildew": {
        "disease_name": "Powdery Mildew (Fungal Coating)",
        "cause": "Caused by various specialized fungal species. Unlike most fungi, it thrives in warm, dry climates with high relative humidity at night.",
        "symptoms": "A white or gray powdery coating covering the surface of leaves, shoots, and stems, causing them to distort or curl.",
        "remedy": "Increase sunlight exposure and thin out dense branches to improve airflow. Spray a mixture of baking soda, mild soap, and water, or use a commercial potassium bicarbonate spray."
    },
    "bacterial_spot": {
        "disease_name": "Bacterial Spot (Pathogen Puncture)",
        "cause": "Caused by Xanthomonas bacteria species. It penetrates plants through microscopic natural openings or physical wounds during rainstorms.",
        "symptoms": "Small, dark, water-soaked spots on leaves that eventually turn purple-brown with distinct yellow halos around them.",
        "remedy": "Avoid working among plants when they are wet. Spray preventative copper-based treatments early in the season. Rotate your crops annually so bacteria die off in the soil."
    },
    "spider_mites": {
        "disease_name": "Spider Mite Infestation (Pest Damage)",
        "cause": "Tiny arachnids that sap vital fluids directly from plant cells. They multiply rapidly in hot, dry, dusty environments.",
        "symptoms": "Fine, dusty webbing underneath leaves accompanied by tiny yellow or white speckling/stippling across the top surface.",
        "remedy": "Blast the undersides of the leaves forcefully with a water hose to dislodge the pests. Treat the plant thoroughly with insecticidal soap or horticultural neem oil."
    },
    "healthy": {
        "disease_name": "Healthy & Disease-Free",
        "cause": "None. The plant environment is well-balanced with optimal watering, rich nutrients, and adequate solar energy.",
        "symptoms": "Vibrant, clean leaf structures with stable coloration and consistent vein growth patterns.",
        "remedy": "Keep up your current maintenance schedule. Continue testing soil moisture before watering and inspect leaf undersides once a week for preventative care."
    }
}

# 2. Configure Image Transformations (must match your training standard)
image_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# 3. Load the AI Model Shell for 7 Classes
# The array index ordering MUST match your training folders alphabetically!
class_names = ["bacterial_spot", "early_blight", "healthy", "late_blight", "leaf_rust", "powdery_mildew", "spider_mites"]
num_classes = len(class_names)

model = models.mobilenet_v3_small()
in_features = model.classifier[3].in_features
model.classifier[3] = nn.Linear(in_features, num_classes)

# Load your model weights file
try:
    model.load_state_dict(torch.load("plant_disease_model.pth"))
    print("-> Successfully loaded 'plant_disease_model.pth' weights file!")
except Exception as e:
    print("-> Note: Starting with placeholder architecture. Re-run train.py to generate updated 7-class weights.")

model.eval()

@app.get("/")
def home():
    return {"message": f"7-Class Plant Disease API is live! Tracking: {class_names}"}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    image_bytes = await file.read()
    image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
    input_tensor = image_transforms(image).unsqueeze(0)
    
    with torch.no_grad():
        outputs = model(input_tensor)
        probabilities = torch.nn.functional.softmax(outputs[0], dim=0)
        _, prediction = torch.max(outputs, 1)
        
        predicted_class = class_names[prediction.item()]
        confidence = probabilities[prediction.item()].item() * 100

    info = DISEASE_INFO.get(predicted_class, {})

    return {
        "status": "success",
        "prediction": predicted_class,
        "confidence": f"{confidence:.2f}%",
        "details": {
            "display_name": info.get("disease_name"),
            "cause_reason": info.get("cause"),
            "symptoms_observed": info.get("symptoms"),
            "treatment_remedy": info.get("remedy")
        }
    }

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)