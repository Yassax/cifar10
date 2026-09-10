from torch import nn

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        # Part 1 learn visual features
        self.features = nn.Sequential(
            nn.Conv2d(in_channels=3, out_channels=32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),

            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2)
        )
        # Part 2 classify 
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_features=64*8*8 , out_features=10)
        )
    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x