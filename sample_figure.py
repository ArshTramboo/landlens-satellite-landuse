"""
sample_figure.py - Show 20 random validation tiles with true vs predicted labels.

Uses the same 80/20 split (seed 42) as train.py, so these are tiles the model
never trained on. Green title = correct, red title = mistake.

Run from the terminal:  python sample_figure.py
"""
import random
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from torchvision import datasets, transforms, models

device = "cuda" if torch.cuda.is_available() else "cpu"

# --- 1. Load the trained model ---------------------------------------------
ckpt = torch.load("model.pt")
classes = ckpt["classes"]
model = models.resnet18()
model.fc = nn.Linear(512, len(classes))
model.load_state_dict(ckpt["model"])
model.to(device).eval()

# Same preprocessing as validation in train.py
tf = transforms.Compose([
    transforms.Resize(128),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

# --- 2. Recreate the same validation split as train.py ----------------------
ds = datasets.EuroSAT("data")  # no transform: we get the raw PIL images
g = torch.Generator().manual_seed(42)
perm = torch.randperm(len(ds), generator=g).tolist()
val_idx = perm[int(0.8 * len(perm)):]

# --- 3. Pick 20 random validation tiles and predict them --------------------
random.seed(7)
picks = random.sample(val_idx, 20)

fig, axes = plt.subplots(4, 5, figsize=(15, 13))
correct = 0
for ax, i in zip(axes.flat, picks):
    img, label = ds[i]
    x = tf(img).unsqueeze(0).to(device)
    with torch.no_grad():
        pred = model(x).argmax(1).item()
    ok = pred == label
    correct += ok
    ax.imshow(img)
    ax.axis("off")
    ax.set_title(f"True: {classes[label]}\nPred: {classes[pred]}",
                 fontsize=9, color="green" if ok else "red")

fig.suptitle(f"ResNet18 on EuroSAT: {correct}/20 random validation tiles correct "
             f"(about 97% on the full validation set)", fontsize=13)
plt.tight_layout()
plt.savefig("sample_predictions.png", dpi=150)
print(f"Saved sample_predictions.png  ({correct}/20 correct)")