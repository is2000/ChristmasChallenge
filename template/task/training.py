import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from model import Network  # Import the Network class from model.py
from data import ChristmasImages  # Import the ChristmasImages class from data.py
import pandas as pd

# Set up device (GPU or CPU)
device = "cpu"

# Hyperparameters
batch_size = 32
learning_rate = 0.001
epochs = 10

# Load datasets
train_path = r"D:\deepl\challenge\dlchallenge_data\data\train"
val_path = r"D:\deepl\challenge\dlchallenge_data\data\val"

train_dataset = ChristmasImages(path=train_path, training=True)
val_dataset = ChristmasImages(path=val_path, training=False)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

# Initialize the model
model = Network().to(device)

# Define loss function and optimizer
criterion = torch.nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=learning_rate)

# Function to train the model
def train_model(model, train_loader, criterion, optimizer, device, epochs):
    model.train()  # Set the model to training mode
    for epoch in range(epochs):
        running_loss = 0.0
        correct_preds = 0
        total_preds = 0
        for batch_idx, (images, labels) in enumerate(train_loader):
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()

            outputs = model(images)
            print("Output shape:", outputs.shape)  # Check the output shape

            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            
            _, predicted = torch.max(outputs, 1)
            correct_preds += (predicted == labels).sum().item()
            total_preds += labels.size(0)

            if batch_idx % 100 == 0:  # Print loss every 100 batches
                print(f'Epoch [{epoch+1}/{epochs}], Batch [{batch_idx}/{len(train_loader)}], Loss: {loss.item()}')

        epoch_loss = running_loss / len(train_loader)
        accuracy = 100 * correct_preds / total_preds
        print(f'Epoch [{epoch+1}/{epochs}] Loss: {epoch_loss:.4f}, Accuracy: {accuracy:.2f}%')

# Function to evaluate the model
def evaluate_model_and_save(model, loader, device, output_file="predictions.csv", output_file_with_id="predictions_with_id.csv"):
    model.eval()
    predictions = []
    image_ids = []
    
    with torch.no_grad():
        for batch_idx, (images, _) in enumerate(loader):  # Ignore labels, since we're predicting
            images = images.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            
            predictions.extend(predicted.cpu().numpy())  # Convert to list
            
            # Assuming images are loaded in the same order as filenames in the dataset
            batch_size = images.size(0)
            image_ids.extend([f"img_{batch_idx * batch_size + i}" for i in range(batch_size)])  # Assign sequential IDs

    # Ensure 160 predictions (if required, slice the list)
    if len(predictions) > 160:
        predictions = predictions[:160]
        image_ids = image_ids[:160]

    # Save predictions without IDs
    df = pd.DataFrame(predictions, columns=["label"])
    df.to_csv(output_file, index=False)
    print(f"Predictions saved to {output_file}")

    # Save predictions with image IDs
    df_with_id = pd.DataFrame({"image_id": image_ids, "label": predictions})
    df_with_id.to_csv(output_file_with_id, index=False)
    print(f"Predictions with image IDs saved to {output_file_with_id}")

# Train the model
train_model(model, train_loader, criterion, optimizer, device, epochs)

# Evaluate the model
evaluate_model_and_save(model, val_loader, device)

# Save the model weights
model.save_model()

print("Finished")
