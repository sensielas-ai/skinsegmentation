import torch
import cv2
import os
import numpy as np
from model_unetpp import build_unetpp

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using:", device)

model = build_unetpp().to(device)
model.load_state_dict(torch.load("./outputs/unetpp_isic.pth", map_location=device))
model.eval()

def predict_image(img_path):
    img = cv2.imread(img_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    img_resized = cv2.resize(img, (256, 256))
    tensor = torch.tensor(img_resized).permute(2, 0, 1).float() / 255.0
    tensor = tensor.unsqueeze(0).to(device)

    with torch.no_grad():
        pred = model(tensor)
        pred = torch.sigmoid(pred).cpu().numpy()[0, 0]

    mask = (pred > 0.5).astype(np.uint8) * 255
    return img_resized, mask

# Select one of your images to test
TEST_IMG = r"G:\My Drive\ISIC2018\ISIC2018_Task1-2_Training_Input\ISIC_0000000.jpg"

os.makedirs("./outputs", exist_ok=True)

image, mask = predict_image(TEST_IMG)

cv2.imwrite("./outputs/test_image.png", cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
cv2.imwrite("./outputs/test_mask.png", mask)

print("✔ Prediction completed!")
print("Saved: outputs/test_image.png & outputs/test_mask.png")

