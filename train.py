import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import os

# ==========================================
# STEP 1 & 2: DATA LOADING AND PREPROCESSING
# ==========================================

# Define directories
TRAIN_DIR = "dataset/train"
VALID_DIR = "dataset/validation"

# Check if folders exist
if not os.path.exists(TRAIN_DIR) or not os.path.exists(VALID_DIR):
    print("\n[STOP] Error: Your 'dataset/train' or 'dataset/validation' folders could not be found.")
    print(f"Current working directory is: {os.getcwd()}")
    print("Please make sure your folder names are exactly lowercase 'dataset', 'train', and 'validation'.")
    exit()

# Image configurations - Standard resizing and normalization
image_transforms = transforms.Compose([
    transforms.Resize((224, 224)),       
    transforms.ToTensor(),               
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

print("Loading images from folders...")
train_dataset = datasets.ImageFolder(root=TRAIN_DIR, transform=image_transforms)
valid_dataset = datasets.ImageFolder(root=VALID_DIR, transform=image_transforms)

# Create loaders
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
valid_loader = DataLoader(valid_dataset, batch_size=32, shuffle=False)

# This automatically detects how many disease folders you have created!
num_classes = len(train_dataset.classes)
print(f"-> Success! Detected classes: {train_dataset.classes}")
print(f"-> Number of training images: {len(train_dataset)}")
print(f"-> Number of validation images: {len(valid_dataset)}")


# ==========================================
# STEP 3: INITIALIZE THE MODEL ARCHITECTURE
# ==========================================

print(f"\nInitializing MobileNetV3 for {num_classes} plant categories...")
import torchvision.models as models
model = models.mobilenet_v3_small(weights='IMAGENET1K_V1')

# Freeze foundational feature extraction layers
for param in model.parameters():
    param.requires_grad = False

# Swap the final classification layer to map out to your exact folder count
in_features = model.classifier[3].in_features
model.classifier[3] = nn.Linear(in_features, num_classes)
print("-> AI Model Architecture configured successfully!")


# ==========================================
# STEP 4: LOSS, OPTIMIZER, AND TRAINING LOOP
# ==========================================

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.classifier.parameters(), lr=0.001)

# Increased to 7 epochs since we have 7 classes to learn now!
num_epochs = 7
print(f"\nStarting training loop for {num_epochs} epochs...")

for epoch in range(num_epochs):
    model.train()
    running_loss = 0.0
    correct_train = 0
    total_train = 0
    
    for images, labels in train_loader:
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item() * images.size(0)
        _, predicted = torch.max(outputs, 1)
        total_train += labels.size(0)
        correct_train += (predicted == labels).sum().item()
        
    epoch_loss = running_loss / len(train_dataset)
    epoch_acc = (correct_train / total_train) * 100
    
    # Validation Phase
    model.eval()
    correct_val = 0
    total_val = 0
    
    with torch.no_grad():
        for images, labels in valid_loader:
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            total_val += labels.size(0)
            correct_val += (predicted == labels).sum().item()
            
    val_acc = (correct_val / total_val) * 100 if total_val > 0 else 0.0
    print(f"Epoch {epoch+1}/{num_epochs} -> Train Loss: {epoch_loss:.4f} | Train Acc: {epoch_acc:.2f}% | Val Acc: {val_acc:.2f}%")

print("\nTraining Complete!")

# Save the final trained weights configuration
torch.save(model.state_dict(), "plant_disease_model.pth")
print("Model saved successfully as 'plant_disease_model.pth'!")

print("\n[IMPORTANT INFO FOR YOUR API]")
print(f"Ensure the 'class_names' list in main.py exactly matches this order: {train_dataset.classes}")