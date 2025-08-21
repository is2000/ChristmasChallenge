import torch
import torch.nn.functional as F
import torch.optim as optim
import pandas as pd
from torch.utils.data import DataLoader
from model import Network  # Import the Network class from model.py
from data import ChristmasImages  # Import the ChristmasImages class from data.py

# Set up device (GPU or CPU)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Hyperparameters
batch_size = 32
epochs = 10

# Load the pre-trained model
model_path = r"D:\deepl\challenge\template\task\model.pkl"
model = Network().to(device)
model.load_state_dict(torch.load(model_path, map_location=device))
model.eval()

# Load datasets
train_path = r"D:\deepl\challenge\dlchallenge_data\data\train"
val_path = r"D:\deepl\challenge\dlchallenge_data\data\val"

train_dataset = ChristmasImages(path=train_path, training=True)
val_dataset = ChristmasImages(path=val_path, training=False)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

# Function to generate predictions
def generate_predictions(model, loader, device):
    predictions = []
    image_ids = []
    
    model.eval()  # Ensure model is in evaluation mode
    
    with torch.no_grad():
        for idx, data in enumerate(loader):
            if len(data) == 2:  # If both images and labels are returned
                images, labels = data
            else:  # If only images are returned (for evaluation)
                images = data
                labels = torch.zeros(len(images), dtype=torch.long)  # Mock labels (useful for evaluation only)
            
            # Debug: Print the shape of images to understand the dimensions
            print(f"Shape of images at index {idx}: {len(images)}D")
            print(f"Image shape: {images.shape if hasattr(images, 'shape') else 'No shape'}")
            
            # Convert images list to tensor (if not already)
            if isinstance(images, list):
                images = torch.stack([torch.tensor(img) for img in images]).float()
            
            # Ensure the images have 3 channels (RGB) and are resized to the expected size
            if images.ndimension() == 3:  # If the images are 3D (i.e., a single image)
                images = images.unsqueeze(0)  # Add batch dimension (1, channels, height, width)
            elif images.ndimension() == 4:  # If the images are 4D (batch_size, channels, height, width)
                pass
            elif images.ndimension() == 5:  # If images have an extra dimension
                images = images.squeeze(0)  # Remove the extra dimension
            else:
                raise ValueError(f"Unexpected image dimension: {images.ndimension()}")
            
            # Ensure the images are on the correct device (GPU or CPU)
            images = images.to(device)
            
            # Perform a forward pass to get predictions
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)  # Get the predicted labels
            
            for i in range(len(predicted)):
                image_ids.append(idx * len(images) + i)  # Assuming images are ordered by index
                predictions.append(predicted[i].item())
    
    return image_ids, predictions

image_ids, predictions = generate_predictions(model, val_loader, device)

# Create DataFrame for submission
submission_df = pd.DataFrame({
    'Id': image_ids,      # Image ID from filenames (0.png -> 0)
    'Category': predictions  # Predicted categories
})

# Save to CSV
submission_df.to_csv('submission.csv', index=False, header=True)

print("Submission file generated successfully!")