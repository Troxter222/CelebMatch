import torch
import torch.nn as nn
import torch.optim as optim

from tqdm import tqdm

from dataset import get_dataloaders
from models import CelbNet

def train(epochs: int = 10, batch_size: int = 32, lr: float = 1e-4) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    train_loader, val_loader, classes = get_dataloaders(data_dir="./data", batch_size=batch_size, img_size=128)
    num_classes = len(classes)
    print(f"Loaded {num_classes} classes.")

    try:
        model = CelbNet(num_classes=num_classes).to(device)
    except TypeError:
        model = CelbNet().to(device)

    loss_fn = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(params=model.parameters(), lr=lr)

    best_val_acc = 0.0

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        train_corrects = 0
        total_train_samples = 0

        train_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} [Train]")

        for inputs, labels in train_bar:
            inputs, labels = inputs.to(device), labels.to(device)
            y_pred = model(inputs)
            loss = loss_fn(y_pred, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * inputs.size(0)
            _, preds = torch.max(y_pred, 1)
            train_corrects += torch.sum(preds == labels.data).item()
            total_train_samples += inputs.size(0)

            train_bar.set_postfix(loss=f"{loss.item():.4f}")
    
        epoch_train_loss = train_loss / total_train_samples
        epoch_train_acc = train_corrects / total_train_samples

        model.eval()
        val_loss = 0.0
        val_corrects = 0
        total_val_samples = 0

        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)

                outputs = model(inputs)
                loss = loss_fn(outputs, labels)

                val_loss += loss.item() * inputs.size(0)
                _, preds = torch.max(outputs, 1)
                val_corrects += torch.sum(preds == labels.data).item()
                total_val_samples += inputs.size(0)

        epoch_val_loss = val_loss / total_val_samples
        epoch_val_acc = val_corrects / total_val_samples

        print(f"\nEpoch {epoch+1}/{epochs} Summary:")
        print(f"Train Loss: {epoch_train_loss:.4f} | Train Acc: {epoch_train_acc:.4f}")
        print(f"Val Loss: {epoch_val_loss:.4f} | Val Acc: {epoch_val_acc:.4f}")

        if epoch_val_acc > best_val_acc:
            best_val_acc = epoch_val_acc
            torch.save(model.state_dict(), "best_model.pth")
            print("=> Saved new best model weights!")
        print("-" * 50)

if __name__ == "__main__":
    train(epochs=10, batch_size=16)
