"""Simple CNN image classifier in PyTorch, trained on CIFAR-10.

Usage:
    python image_classifier.py train --epochs 10
    python image_classifier.py evaluate
    python image_classifier.py predict --image path/to/image.jpg
"""

import argparse

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

CLASSES = ["airplane", "car", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck"]
MODEL_PATH = "cnn_cifar10.pth"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Normalize images with the CIFAR-10 mean and std
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
])

# Random flips and crops on training images only, to reduce overfitting
train_transform = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.RandomCrop(32, padding=4),
    transform,
])


class SimpleCNN(nn.Module):
    """Three conv blocks followed by two fully connected layers."""

    def __init__(self, num_classes=10):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2)
        self.dropout = nn.Dropout(0.3)
        self.fc1 = nn.Linear(128 * 4 * 4, 256)
        self.fc2 = nn.Linear(256, num_classes)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))  # 32x32 -> 16x16
        x = self.pool(F.relu(self.conv2(x)))  # 16x16 -> 8x8
        x = self.pool(F.relu(self.conv3(x)))  # 8x8 -> 4x4
        x = torch.flatten(x, 1)
        x = self.dropout(F.relu(self.fc1(x)))
        return self.fc2(x)


def get_loaders(batch_size=64):
    train_set = datasets.CIFAR10("data", train=True, download=True, transform=train_transform)
    test_set = datasets.CIFAR10("data", train=False, download=True, transform=transform)
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False)
    return train_loader, test_loader


def evaluate(model, loader):
    """Return overall accuracy and accuracy per class."""
    model.eval()
    correct = 0
    total = 0
    class_correct = [0] * len(CLASSES)
    class_total = [0] * len(CLASSES)

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            predictions = model(images).argmax(dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)
            for label, pred in zip(labels, predictions):
                class_total[label] += 1
                class_correct[label] += int(label == pred)

    per_class = {name: class_correct[i] / class_total[i] for i, name in enumerate(CLASSES)}
    return correct / total, per_class


def train(epochs=10, lr=0.001, batch_size=64):
    train_loader, test_loader = get_loaders(batch_size)
    model = SimpleCNN().to(DEVICE)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    best_accuracy = 0.0

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            loss = loss_fn(model(images), labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        accuracy, _ = evaluate(model, test_loader)
        avg_loss = running_loss / len(train_loader)
        print(f"Epoch {epoch}/{epochs}  loss={avg_loss:.3f}  test_acc={accuracy:.3f}")

        # Keep only the best model
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            torch.save(model.state_dict(), MODEL_PATH)

    print(f"Best test accuracy: {best_accuracy:.3f}. Saved to {MODEL_PATH}")


def load_model():
    model = SimpleCNN().to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()
    return model


def run_evaluation():
    _, test_loader = get_loaders()
    accuracy, per_class = evaluate(load_model(), test_loader)
    print(f"Test accuracy: {accuracy:.3f}")
    for name, value in per_class.items():
        print(f"  {name:<10} {value:.3f}")


def predict(image_path):
    model = load_model()
    image = Image.open(image_path).convert("RGB").resize((32, 32))
    tensor = transform(image).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        probs = F.softmax(model(tensor), dim=1)[0]
    top = probs.argmax().item()
    print(f"Prediction: {CLASSES[top]} ({probs[top]:.2f})")


def main():
    parser = argparse.ArgumentParser(description="CIFAR-10 CNN classifier")
    parser.add_argument("mode", choices=["train", "evaluate", "predict"])
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--image", help="Image path for predict mode")
    args = parser.parse_args()

    if args.mode == "train":
        train(args.epochs, args.lr)
    elif args.mode == "evaluate":
        run_evaluation()
    else:
        predict(args.image)


if __name__ == "__main__":
    main()
