# CIFAR-10 Image Classification with PyTorch

A PyTorch project for learning and practicing image classification on the CIFAR-10 dataset, with an emphasis on clean project structure, reproducible experiments, and progressively more advanced training workflows.

## Project Goals

Build a complete image-classification pipeline with PyTorch
Work with RGB color images and a more challenging dataset than MNIST
Practice dataset splitting, normalization, and data augmentation
Build and progressively improve CNN architectures
Use reproducible training and validation experiments
Introduce learning-rate scheduling and early stopping
Evaluate and interpret model performance
Compare a custom PyTorch workflow with higher-level frameworks later in the project

## Dataset

CIFAR-10 contains 60,000 RGB images of size 32 × 32, divided into 10 classes:

airplane
automobile
bird
cat
deer
dog
frog
horse
ship
truck

The original training set contains 50,000 images. This project splits it into:

Training: 45,000
Validation: 5,000
Test: 10,000

Training data uses random horizontal flipping and random cropping for data augmentation. Validation and test data use deterministic preprocessing.

## Project Structure

cifar10/
├── checkpoints/
├── data/
├── figures/
├── notebooks/
├── results/
├── src/
│   └── cifar10/
│       ├── __init__.py
│       ├── data.py
│       ├── models.py
│       ├── train.py
│       ├── evaluate.py
│       └── utils.py
├── .gitignore
├── .python-version
├── pyproject.toml
├── README.md
└── uv.lock

## Current Baseline

The first baseline uses a simple convolutional neural network:

Input: 3 × 32 × 32 RGB image

Conv2d: 3 → 32, 3×3, padding=1
ReLU
MaxPool: 2×2

Conv2d: 32 → 64, 3×3, padding=1
ReLU
MaxPool: 2×2

Flatten

Linear: 64×8×8 → 10

Training uses:

Adam optimizer
CrossEntropyLoss
ReduceLROnPlateau learning-rate scheduler
Early stopping
CIFAR-10 channel normalization
MPS when available on Apple Silicon

## Initial Results

The first training run reached approximately:

Metric	Result
Training accuracy	~79.1%
Validation accuracy	~78.4%
Validation loss	~0.63
Final learning rate	7.8125 × 10⁻⁶
Epochs	80

This provides the baseline against which subsequent model and training improvements will be compared.

## Development Approach

The project is developed progressively:

Establish a clean and reproducible PyTorch project structure
Build a simple CNN baseline
Improve the model and training strategy
Introduce configuration management
Track experiments
Analyze errors and model behavior
Explore more advanced CNN architectures
Compare different training frameworks and workflows

The goal is not only to achieve high accuracy, but also to understand the architecture and workflow behind a maintainable machine-learning project.