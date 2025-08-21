import os
from typing import Optional
import torch
from torch.utils.data import Dataset, DataLoader
import csv
from tqdm.auto import tqdm
from data import ChristmasImages  # Assuming this is in the same directory
from model import Network  # Assuming this is in the same directory

# Evaluation Script
def evaluate():
    # Paths
    path = r"D:\deepl\challenge\dlchallenge_data"
    model_path = r"D:\deepl\challenge\template\task\model.pkl"
    
    # Load the model
    model = Network()
    model.eval()
    model.load_state_dict(torch.load(model_path, map_location=torch.device('cpu')))
    
    # Create test loader
    loader = DataLoader(TestSet(path), batch_size=1)
    
    # Evaluate model
    accuracy = TestSet.evaluate(model, loader, device=torch.device('cpu'))
    
    print(f"Accuracy on the test set: {accuracy * 100:.2f}%")
    return accuracy

# Test Dataset
class TestSet(Dataset):
    def __init__(self, path):
        super().__init__()
        self.dataset = ChristmasImages(path + r'\data\val', training=False)
        
        # Read CSV file for labels
        self.labels = {}
        csv_path = path + r'\data\val\val.csv'
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"CSV file {csv_path} not found! Please create it.")
        
        with open(csv_path) as file:
            reader = csv.reader(file)
            next(reader)  # Skip header
            for row in reader:
                self.labels[int(row[0])] = int(row[1])

    def __len__(self):
        return len(self.labels)
    
    def __getitem__(self, idx):
        # Ensure consistent indexing between images and labels
        image = self.dataset[idx][0]  # Load image by index
        label = self.labels[idx]  # Match label from CSV
        return image, label

    @staticmethod
    def evaluate(model, loader, device: Optional[torch.device] = None):
        if device is None:
            device = torch.device('cpu')

        model = model.to(device)
        accuracy = 0.0

        with torch.no_grad():
            it = tqdm(loader, desc='Evaluating', leave=False)
            for i, (image, label) in enumerate(it):
                image, label = image.to(device), label.to(device)
                _, prediction = model(image).max(dim=1)
                accuracy += (prediction == label).sum().item()

        model.cpu()
        accuracy /= len(loader)
        return accuracy
    
if __name__ == "__main__":
    evaluate()
    print("finished")