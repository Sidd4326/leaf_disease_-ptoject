import torch
import torch.nn as nn
import torchvision.models as models
from torchvision import transforms
from PIL import Image
import os


# 1. Define the exact same image preparation steps we used during training
image_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# 2. Re-create the model shell (matching your 2 plant categories)
num_classes = 2
model = models.mobilenet_v3_small()
in_features = model.classifier[3].in_features
model.classifier[3] = nn.Linear(in_features, num_classes)

# 3. Load your trained weights into the shell
model.load_state_dict(torch.load("plant_disease_model.pth"))
model.eval() # Put the model into evaluation mode

# 4. Your Class Labels (Must match the exact alphabet order from training)
class_names = ['blight', 'healthy']

def predict_leaf(image_path):
    if not os.path.exists(image_path):
        print(f"Error: Could not find an image at {image_path}")
        return
        
    # Open image, process it, and add an extra dimension (batch dimension)
    image = Image.open(image_path).convert('RGB')
    input_tensor = image_transforms(image).unsqueeze(0)
    
    # Run the image through the AI brain
    with torch.no_grad():
        outputs = model(input_tensor)
        _, prediction = torch.max(outputs, 1)
        predicted_class = class_names[prediction.item()]
        
    print(f"\n[AI RESULT] The leaf in '{image_path}' is predicted to be: **{predicted_class.upper()}**")

# =====================================================================
# TEST IT: Put a random test image named 'test_leaf.jpg' in your main folder,
# or change this path string below to point directly to any leaf image!
# =====================================================================
predict_leaf("test.jpeg")