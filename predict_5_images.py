import torch
import cv2
import numpy as np
import os
import matplotlib.pyplot as plt
from model_unetpp import build_unetpp

IMG_DIR = r"G:\My Drive\ISIC2018\ISIC2018_Task1-2_Training_Input"
MODEL_PATH = "./outputs/unetpp_isic.pth"

device = "cuda" if torch.cuda.is_available() else "cpu"

model = build_unetpp().to(device)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.eval()

def predict_single(img_path):
    img = cv2.imread(img_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img, (256, 256))

    tensor_img = torch.tensor(img_resized).permute(2, 0, 1).unsqueeze(0).float().to(device) / 255.0

    with torch.no_grad():
        pred = torch.sigmoid(model(tensor_img)).cpu().numpy()[0, 0]
    pred_mask = (pred > 0.5).astype("uint8")

    return img_resized, pred_mask

import random

images_list = random.sample(
    [f for f in os.listdir(IMG_DIR) if f.endswith(".jpg")],
    5
)



plt.figure(figsize=(12, 10))
for i, img_name in enumerate(images_list):
    img_path = os.path.join(IMG_DIR, img_name)
    img, pred_mask = predict_single(img_path)

    plt.subplot(5, 2, 2*i+1)
    plt.imshow(img)
    plt.title(f"Original {img_name}")
    plt.axis("off")

    plt.subplot(5, 2, 2*i+2)
    plt.imshow(pred_mask, cmap="gray")
    plt.title("Predicted Mask")
    plt.axis("off")

plt.tight_layout()
plt.show()
