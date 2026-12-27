"""Image-only benign/malignant classifier on BreakHis, split by PATIENT.
Run in Google Colab with a GPU:  !python train_image_only.py
"""
import glob, os, random
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score, recall_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import efficientnet_b4, EfficientNet_B4_Weights

SEED, EPOCHS, BATCH = 42, 8, 16


def find_images(root):
    items = []
    for path in glob.glob(os.path.join(root, "**", "*.png"), recursive=True):
        name = os.path.basename(path)          # SOB_B_A-14-22549AB-40-001.png
        if not name.startswith("SOB_"):
            continue
        label = 1 if name.startswith("SOB_M") else 0
        patient = name.split("-")[2]           # 22549AB
        items.append((path, label, patient))
    return items


def split_by_patient(items):
    """70% / 15% / 15% of patients. A patient is in only one group."""
    rng = random.Random(SEED)
    groups = {"train": set(), "val": set(), "test": set()}
    for label in (0, 1):
        patients = sorted({p for _, y, p in items if y == label})
        rng.shuffle(patients)
        a, b = round(0.70 * len(patients)), round(0.85 * len(patients))
        groups["train"].update(patients[:a])
        groups["val"].update(patients[a:b])
        groups["test"].update(patients[b:])
    return {k: [i for i in items if i[2] in v] for k, v in groups.items()}


class Images(Dataset):
    def __init__(self, items, train):
        self.items = items
        steps = [transforms.Resize((224, 224))]
        if train:  # small random changes, only for training
            steps += [transforms.RandomHorizontalFlip(), transforms.RandomVerticalFlip(),
                      transforms.ColorJitter(0.2, 0.2, 0.2)]
        steps += [transforms.ToTensor(),
                  transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])]
        self.transform = transforms.Compose(steps)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, label, _ = self.items[i]
        return self.transform(Image.open(path).convert("RGB")), label


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    labels, probs = [], []
    for x, y in loader:
        probs += torch.softmax(model(x.to(device)), 1)[:, 1].cpu().tolist()
        labels += y.tolist()
    preds = [int(p >= 0.5) for p in probs]
    return {"accuracy": accuracy_score(labels, preds),
            "recall (malignant)": recall_score(labels, preds),
            "recall (benign)": recall_score(labels, preds, pos_label=0),
            "F1 (malignant)": f1_score(labels, preds),
            "ROC-AUC": roc_auc_score(labels, probs)}


def main():
    import kagglehub
    torch.manual_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    items = find_images(kagglehub.dataset_download("ambarish/breakhis"))
    assert items, "No images found"
    data = split_by_patient(items)
    for name, part in data.items():
        print(name, len(part), "images,", len({p for *_, p in part}), "patients")
    loaders = {k: DataLoader(Images(v, k == "train"), batch_size=BATCH,
                             shuffle=(k == "train"), num_workers=2)
               for k, v in data.items()}

    model = efficientnet_b4(weights=EfficientNet_B4_Weights.IMAGENET1K_V1)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, 2)
    model.to(device)

    # malignant images are more common, so give benign mistakes more weight
    counts = [sum(y == c for _, y, _ in data["train"]) for c in (0, 1)]
    weights = torch.tensor([sum(counts) / (2 * c) for c in counts], device=device)
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

    best = 0.0
    for epoch in range(1, EPOCHS + 1):
        model.train()
        for x, y in loaders["train"]:
            optimizer.zero_grad()
            loss_fn(model(x.to(device)), y.to(device)).backward()
            optimizer.step()
        val = evaluate(model, loaders["val"], device)
        print(f"epoch {epoch}: val AUC {val['ROC-AUC']:.3f}")
        if val["ROC-AUC"] > best:     # choose the model using validation, not test
            best = val["ROC-AUC"]
            torch.save(model.state_dict(), "best_image_model.pth")

    model.load_state_dict(torch.load("best_image_model.pth", map_location=device))
    print("\nTEST RESULTS")
    for name, value in evaluate(model, loaders["test"], device).items():
        print(f"{name}: {value:.3f}")


if __name__ == "__main__":
    main()
