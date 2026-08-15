import torch
from PIL import Image
from transformers import (
    RobertaTokenizerFast,
    RobertaForSequenceClassification,
    ViTImageProcessor,
    ViTForImageClassification,
)


TEXT_MODEL_PATH = "checkpoints/roberta_disaster_text"
IMAGE_MODEL_PATH = "checkpoints/vit_disaster_image"


# ---------------------------------------------------------
# LOAD TEXT MODEL
# ---------------------------------------------------------

print("Loading text model...")

tokenizer = RobertaTokenizerFast.from_pretrained(TEXT_MODEL_PATH)

text_model = RobertaForSequenceClassification.from_pretrained(
    TEXT_MODEL_PATH
)

text_model.eval()


# ---------------------------------------------------------
# LOAD IMAGE MODEL
# ---------------------------------------------------------

print("Loading image model...")

image_processor = ViTImageProcessor.from_pretrained(
    IMAGE_MODEL_PATH
)

image_model = ViTForImageClassification.from_pretrained(
    IMAGE_MODEL_PATH
)

image_model.eval()


# ---------------------------------------------------------
# ANALYZE TEXT
# ---------------------------------------------------------

def analyze_text(text):

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128
    )

    with torch.no_grad():
        outputs = text_model(**inputs)

    prediction = torch.argmax(outputs.logits, dim=-1).item()

    if prediction == 1:
        result = "DISASTER"
    else:
        result = "NOT DISASTER"

    return result


# ---------------------------------------------------------
# ANALYZE IMAGE
# ---------------------------------------------------------

def analyze_image(image):

    if isinstance(image, str):
        image = Image.open(image).convert("RGB")
    else:
        image = image.convert("RGB")

    inputs = image_processor(
        images=image,
        return_tensors="pt"
    )

    with torch.no_grad():
        outputs = image_model(**inputs)

    prediction = torch.argmax(
        outputs.logits,
        dim=-1
    ).item()

    if prediction == 1:
        result = "DAMAGE"
    else:
        result = "NO DAMAGE"

    return result


# ---------------------------------------------------------
# MULTIMODAL AGENT
# ---------------------------------------------------------

def analyze_multimodal(text, image):

    text_result = analyze_text(text)

    image_result = analyze_image(image)

    if text_result == "DISASTER" and image_result == "DAMAGE":

        final_result = "HIGH CONFIDENCE DISASTER"

    elif text_result == "DISASTER" or image_result == "DAMAGE":

        final_result = "POSSIBLE DISASTER"

    else:

        final_result = "NO STRONG DISASTER EVIDENCE"

    return {
        "text_analysis": text_result,
        "image_analysis": image_result,
        "final_verdict": final_result
    }


# ---------------------------------------------------------
# TEST
# ---------------------------------------------------------

if __name__ == "__main__":

    print("\nTesting text model...")

    text = "Severe flooding has destroyed homes and roads."

    print("Text:", text)
    print("Prediction:", analyze_text(text))

    print("\nTesting image model...")

    image_path = (
        "data/Satellite Images of Hurricane Damage/"
        "test_another/damage"
    )

    import os

    images = [
        f for f in os.listdir(image_path)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    ]

    if images:

        test_image = os.path.join(
            image_path,
            images[0]
        )

        print("Image:", test_image)

        print(
            "Prediction:",
            analyze_image(test_image)
        )

    print("\nMultimodal test...")

    if images:

        result = analyze_multimodal(
            text,
            test_image
        )

        print("\nFINAL REPORT")
        print("----------------------------")
        print("Text:", result["text_analysis"])
        print("Image:", result["image_analysis"])
        print("Verdict:", result["final_verdict"])