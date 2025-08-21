import os
import csv

# Path to your validation images folder
val_images_path = r"D:\deepl\challenge\dlchallenge_data\data\val"

# Output path for the val.csv file
output_csv_path = os.path.join(val_images_path, "val.csv")

# Logic to assign labels (modify as per your dataset)
# Example: Images 0-49 belong to class 0, 50-99 belong to class 1, etc.
def assign_label(image_name):
    image_number = int(image_name.split('.')[0])  # Extract number from "0.png", "1.png", etc.
    return image_number % 10  # Example: Cycle labels from 0 to 9

# Create the CSV file
with open(output_csv_path, mode="w", newline="") as csv_file:
    writer = csv.writer(csv_file)
    writer.writerow(["image", "label"])  # Header

    for image_name in sorted(os.listdir(val_images_path)):
        if image_name.endswith(".png"):  # Ensure only image files are processed
            label = assign_label(image_name)
            writer.writerow([image_name, label])

print(f"'val.csv' has been created at {output_csv_path}")