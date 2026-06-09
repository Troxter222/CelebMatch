import torch
import torch.nn as nn

class CelbNet(nn.Module):
    def __init__(self, num_classes: int = 105, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self.featuers = nn.Sequential(
            nn.Conv2d(3, 64, 3, 1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(64, 128, 3, 1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(128, 256, 3, 1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            nn.AdaptiveAvgPool2d((1, 1))
        )

        self.classifier = nn.Sequential(
            nn.Flatten(), # [batch, 256, 1, 1]

            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = self.featuers(x)
        x = self.classifier(x)

        return x


if __name__ == "__main__":
    model = CelbNet(num_classes=105)

    test_input = torch.randn(1, 3, 224, 224)
    oputput = model(test_input)
    print(f"Output: {oputput.shape}")
