import os
import torch

from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from sklearn.model_selection import train_test_split

def get_dataloaders(data_dir: str, batch_size: int = 32, val_split: float = 0.2, img_size: int = 224) -> tuple[DataLoader, DataLoader, list[str]]:
    train_transforms = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    val_transforms = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    full_train_dataset = datasets.ImageFolder(root=data_dir, transform=train_transforms)
    full_val_dataset = datasets.ImageFolder(root=data_dir, transform=val_transforms)

    num_images = len(full_train_dataset)
    train_idx, val_idx = train_test_split(
        [i for i in range(0, num_images)],
        test_size=val_split,
        random_state=42
    )

    train_subset = Subset(full_train_dataset, train_idx)
    val_subset = Subset(full_val_dataset, val_idx)

    train_loader = DataLoader(
        train_subset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=2
    )

    val_loader = DataLoader(
        val_subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2
    )

    classes = full_train_dataset.classes

    return train_loader, val_loader, classes


if __name__ == "__main__":
    data_dir = "./data"

    if os.path.exists(data_dir):
        print(f"Dataset: {data_dir}")

        train_loader, val_loader, classes = get_dataloaders(
            data_dir=data_dir, 
            batch_size=32, 
            val_split=0.2, 
            img_size=224
        )

        print(f"Training size: {len(train_loader.dataset)} images")
        print(f"Val size: {len(val_loader.dataset)} images")
        print(f"Batch size in train_loader: {len(train_loader)}")
        print(f"batch size val_loader: {len(val_loader)}")
        print(f"Overall quantity: {len(classes)}")
