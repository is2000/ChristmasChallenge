import os
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np
import csv

'''
def calculate_mean_std(dataset):
    loader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=2)
    mean = 0.
    std = 0.
    total_images = 0

    for images, _ in loader:
        # Compute batch mean and std
        batch_samples = images.size(0)  # Number of images in the batch
        images = images.view(batch_samples, images.size(1), -1)  # Flatten HxW
        mean += images.mean(2).sum(0)  # Sum mean for each channel
        std += images.std(2).sum(0)    # Sum std for each channel
        total_images += batch_samples

    # Divide by total number of images to get overall mean and std
    mean /= total_images
    std /= total_images
    return mean, std

def imshow(img):
    img = img.numpy().transpose((1, 2, 0))  # Convert to HxWxC
    mean = np.array([0.4751, 0.4270, 0.3992])
    std = np.array([0.2235, 0.2205, 0.2208])
    img = std * img + mean  # Unnormalize
    img = np.clip(img, 0, 1)  # Clip values to valid range
    plt.imshow(img)
    plt.axis('off')
    plt.show()
'''

class ChristmasImages(Dataset):
    
    def __init__(self, path, training=True):
        super().__init__()
        self.training = training
        # If training == True, path contains subfolders
        # containing images of the corresponding classes
        # If training == False, path directly contains
        # the test images for testing the classifier
        self.image_paths = []
        self.labels = []

        if self.training:
            classes = sorted(os.listdir(path))
            self.class_to_idx = {cls: idx for idx, cls in enumerate(classes)}
            for cls in classes:
                class_folder = os.path.join(path, cls)
                for img_file in os.listdir(class_folder):
                    self.image_paths.append(os.path.join(class_folder, img_file))
                    self.labels.append(self.class_to_idx[cls])
        else:
            # Validation case: Use val.csv to populate labels
            with open(os.path.join(path, 'val.csv')) as file:
                reader = csv.reader(file)
                next(reader)  # Skip header
                self.image_paths = []
                self.labels = []
                for row in reader:
                    self.image_paths.append(os.path.join(path, row[0]))
                    self.labels.append(int(row[1]))


        self.transform = transforms.Compose([
            transforms.Resize((224,224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.4751, 0.4270, 0.3992], std=[0.2235, 0.2205, 0.2208])
        ])
        
    def __getitem__(self, index):
        # If self.training == False, output (image, )
        # where image will be used as input for your model
        #raise NotImplementedError
        image_path = self.image_paths[index]
        image = Image.open(image_path).convert("RGB")
        image = self.transform(image)

        if self.training:
            label = self.labels[index]
            return image, label
        else:
            return image,
    
    def __len__(self):
        return len(self.image_paths)

if __name__ == '__main__':
    train_path = r"D:\deepl\challenge\dlchallenge_data\data\train"
    val_path = r"D:\deepl\challenge\dlchallenge_data\data\val"

    train_dataset = ChristmasImages(path = train_path, training = True)
    val_dataset = ChristmasImages(path = val_path, training = False)

    #mean, std = calculate_mean_std(train_dataset)

    #print("Dataset Mean:", mean)
    #print("Dataset Std:", std)

    train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=4, shuffle=False)

    for images, labels in train_loader:
        print("Batch of images shape:", images.shape)
        print("Labels:", labels)
        break

    for images, in val_loader:
        print("Batch of val images shape:", images.shape)
        break

    image, = val_dataset[0]
    print("Image shape:", image.shape)

'''
    for images, labels in train_loader:
        print("Labels:", labels)
        imshow(images[0]) 
        imshow(images[1]) 
        imshow(images[2]) 
        imshow(images[3])
        break
'''