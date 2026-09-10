import torch
from pathlib import Path
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"

def load_cifar10(data_dir: Path = DEFAULT_DATA_DIR, batch_size=64, seed=None):
    """
    Load the CIFAR-10 dataset.

    Args:
        data_dir (Path): Directory where the CIFAR-10 dataset is stored.

    Returns:
        train_dataset (torch.utils.data.Dataset): Training dataset.
        test_dataset (torch.utils.data.Dataset): Test dataset.
    """

    if seed is None:
        loader_generator = None
        split_generator = None
    else: 
        loader_generator = torch.Generator().manual_seed(seed)
        split_generator = torch.Generator().manual_seed(seed)

    #transform = transforms.ToTensor()  # Convert images to PyTorch tensors
    
    train_transform = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(32, padding = 4),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.4914, 0.4822, 0.4465), std=(0.2470, 0.2435, 0.2616))
    ])

    val_test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.4914, 0.4822, 0.4465), std=(0.2470, 0.2435, 0.2616))
    ])

    train_dataset_full = datasets.CIFAR10(root=data_dir, train=True, download=True, transform=train_transform)
    validate_dataset_full = datasets.CIFAR10(root=data_dir, train=True, download=False, transform=val_test_transform)
    test_dataset = datasets.CIFAR10(root=data_dir, train=False, download=True, transform=val_test_transform)

    #Organizing train/validate split with indices
    train_size = int(0.9*len(train_dataset_full))
    indices = torch.randperm(len(train_dataset_full), generator=split_generator) # generate random indices
    train_indices = indices[:train_size] # Select the first train_size indices for training
    validate_indices = indices[train_size:] # Select the remaining indices for validation
    print(len(set(train_indices).intersection(set(validate_indices)))) # Check for overlap between train and validation indices, should be 0

    train_dataset = Subset(train_dataset_full, train_indices)
    validate_dataset = Subset(validate_dataset_full, validate_indices)


    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, generator=loader_generator)
    validate_loader = DataLoader(validate_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, validate_loader, test_loader