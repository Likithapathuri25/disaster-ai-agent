from PIL import Image
import torch
from transformers import ViTImageProcessor, ViTForImageClassification


MODEL_PATH = "checkpoints/vit_disaster_image"

# Put the path of any test satellite image here
IMAGE_PATH = "data/Satellite Images of Hurricane Damage/test_another/damage"


processor = ViTImageProcessor.from_pretrained(MODEL_PATH)

model = ViTForImageClassification.from_pretrained(MODEL_PATH)

model.eval()


# Get one image from the test folder
import os

files = [
    f for f in os.listdir(IMAGE_PATH)
    if f.lower().endswith((".jpg", ".jpeg", ".png"))
]

if not files:
    print("No images found!")
    exit()

image_file = os.path.join(IMAGE_PATH, files[0])

print("Testing image:", image_file)

image = Image.open(image_file).convert("RGB")

inputs = processor(images=image, return_tensors="pt")

with torch.no_grad():
    outputs = model(**inputs)

prediction = torch.argmax(outputs.logits, dim=-1).item()

labels = {
    0: "NO DAMAGE",
    1: "DAMAGE"
}

print("--------------------------------")
print("Prediction:", labels[prediction])
print("--------------------------------")