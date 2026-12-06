"""
train.py - Fine-tune a pretrained ResNet18 on the EuroSAT satellite dataset.

EuroSAT: 27,000 Sentinel-2 satellite tiles (64x64 px) in 10 land-use classes
(Forest, River, Highway, Residential, ...). Downloaded automatically on first run.

Run from the terminal:  python train.py
"""
import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms, models
from sklearn.metrics import classification_report


def main():
    # --- 1. Pick the device -------------------------------------------------
    # "cuda" means the NVIDIA GPU. If CUDA is not available we fall back to the CPU.
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Using:", device, torch.cuda.get_device_name(0) if device == "cuda" else "")

    # --- 2. Image preprocessing ---------------------------------------------
    # Mean/std below are the ImageNet statistics the pretrained model expects.
    mean, std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

    # Training images: resized and randomly flipped (data augmentation helps the
    # model generalize, since satellite images have no fixed "up" direction).
    train_tf = transforms.Compose([
        transforms.Resize(128),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    # Validation images: no random augmentation, so results are repeatable.
    test_tf = transforms.Compose([
        transforms.Resize(128),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    # --- 3. Load the dataset ------------------------------------------------
    # download=True fetches EuroSAT (~90 MB) into ./data the first time.
    data_train = datasets.EuroSAT("data", transform=train_tf, download=True)
    data_test = datasets.EuroSAT("data", transform=test_tf)  # same files, no augmentation
    classes = data_train.classes

    # 80/20 train/validation split. A fixed seed (42) makes the split reproducible.
    g = torch.Generator().manual_seed(42)
    perm = torch.randperm(len(data_train), generator=g).tolist()
    n = int(0.8 * len(perm))
    train_ds = Subset(data_train, perm[:n])
    val_ds = Subset(data_test, perm[n:])

    # DataLoaders feed the images in batches of 64. Small batches keep us well
    # inside the 4 GB of VRAM on the RTX 3050. pin_memory speeds up CPU->GPU copies.
    train_dl = DataLoader(train_ds, batch_size=64, shuffle=True, num_workers=2, pin_memory=True)
    val_dl = DataLoader(val_ds, batch_size=64, num_workers=2, pin_memory=True)

    # --- 4. Build the model (transfer learning) -----------------------------
    # Start from ResNet18 pretrained on ImageNet, then replace the last layer
    # so it outputs 10 EuroSAT classes instead of 1000 ImageNet classes.
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, len(classes))
    model = model.to(device)  # <-- this moves the model's weights onto the GPU

    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    # GradScaler enables mixed precision (16-bit math): faster, uses less GPU memory.
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))

    # --- 5. Training loop ---------------------------------------------------
    EPOCHS, best = 5, 0.0  # one epoch = one full pass over the training data
    for ep in range(EPOCHS):
        model.train()
        t0 = time.time()
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)  # move each batch onto the GPU
            optimizer.zero_grad()
            with torch.autocast(device_type=device, enabled=(device == "cuda")):
                loss = loss_fn(model(x), y)    # forward pass
            scaler.scale(loss).backward()      # backward pass (compute gradients)
            scaler.step(optimizer)             # update the weights
            scaler.update()

        # --- Validation: measure accuracy on images the model hasn't trained on
        model.eval()
        correct = 0
        with torch.no_grad():  # no gradients needed, saves memory and time
            for x, y in val_dl:
                x, y = x.to(device), y.to(device)
                correct += (model(x).argmax(1) == y).sum().item()
        acc = correct / len(val_ds)
        print(f"Epoch {ep + 1}/{EPOCHS}  val_acc={acc:.4f}  time={time.time() - t0:.0f}s")

        # Save the model only when it improves, so model.pt is always the best one.
        if acc > best:
            best = acc
            torch.save({"model": model.state_dict(), "classes": classes}, "model.pt")

    # --- 6. Final per-class report using the best saved model ---------------
    model.load_state_dict(torch.load("model.pt")["model"])
    model.eval()
    preds, labels = [], []
    with torch.no_grad():
        for x, y in val_dl:
            preds += model(x.to(device)).argmax(1).cpu().tolist()
            labels += y.tolist()
    print(classification_report(labels, preds, target_names=classes))


# This guard is required on Windows so the DataLoader worker processes
# don't re-run the whole script when they start.
if __name__ == "__main__":
    main()