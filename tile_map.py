"""
tile_map.py - Turn a satellite screenshot into a colored land-use map.

The image is softened slightly (blur), cut into 64x64 tiles, each tile is
classified by the trained model (model.pt), and the predictions are painted
over the image. The map is saved as <image name>_map.png.

Run from the terminal:  python tile_map.py clean.png
"""
import sys
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from PIL import Image, ImageFilter
from torchvision import transforms, models

device = "cuda" if torch.cuda.is_available() else "cpu"

# Blur strength. EuroSAT tiles are soft (10 m per pixel), so sharper images
# are softened to look more like the training data. Set to 0 for no blur.
BLUR = 0

# --- 1. Load the trained model ---------------------------------------------
ckpt = torch.load("model.pt")
classes = ckpt["classes"]
model = models.resnet18()
model.fc = nn.Linear(512, len(classes))  # same architecture as in train.py
model.load_state_dict(ckpt["model"])
model.to(device).eval()  # eval() switches the model to prediction mode

# Same preprocessing as validation in train.py
tf = transforms.Compose([
    transforms.Resize(128),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

# --- 2. Load the image, soften it, and cut it into tiles --------------------
img = Image.open(sys.argv[1]).convert("RGB")  # image path comes from the command line
if BLUR > 0:
    img = img.filter(ImageFilter.GaussianBlur(BLUR))

T = 64  # tile size in pixels (EuroSAT tiles are 64x64)
w, h = (img.width // T) * T, (img.height // T) * T  # trim edges so tiles divide evenly
img = img.crop((0, 0, w, h))
rows, cols = h // T, w // T

tiles = [tf(img.crop((c * T, r * T, c * T + T, r * T + T)))
         for r in range(rows) for c in range(cols)]

# --- 3. Classify every tile on the GPU, 128 at a time -----------------------
preds = []
with torch.no_grad():
    for i in range(0, len(tiles), 128):
        batch = torch.stack(tiles[i:i + 128]).to(device)
        preds += model(batch).argmax(1).cpu().tolist()
grid = np.array(preds).reshape(rows, cols)  # one class number per tile

# --- 4. Paint the map -------------------------------------------------------
cmap = plt.get_cmap("tab10")  # 10 distinct colors, one per class
overlay = np.zeros((rows, cols, 4))
for k in range(len(classes)):
    overlay[grid == k] = (*cmap(k)[:3], 0.55)  # 0.55 = semi-transparent

fig, ax = plt.subplots(1, 2, figsize=(14, 7))
ax[0].imshow(img)
ax[0].set_title("Satellite image (softened)" if BLUR > 0 else "Satellite image")
ax[0].axis("off")
ax[1].imshow(img)
ax[1].imshow(overlay, extent=(0, w, h, 0))
ax[1].axis("off")
ax[1].set_title("AI land-use map")
ax[1].legend(handles=[Patch(color=cmap(k), label=c) for k, c in enumerate(classes)],
             loc="lower right", fontsize=7)
plt.tight_layout()

# Save under a name based on the image, so earlier maps are never overwritten
out = sys.argv[1].rsplit(".", 1)[0] + "_map.png"
plt.savefig(out, dpi=150)
print("Saved", out)

# Print the share of tiles per class
for k, name in enumerate(classes):
    share = 100 * (grid == k).sum() / grid.size
    if share > 0:
        print(f"    {name}: {share:.0f}%")