
import random
import numpy as np
import torch
import matplotlib.pyplot as plt

#Defining a function to set the random seed for reproducibility
def set_seed(seed):
    """
    Set the random seed for reproducibility.

    Parameters
    ----------
    seed : int
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    #torch.cuda.manual_seed_all(seed)

def plot_loss_history(history, save_path=None):
    """
    Plot training and validation loss over epochs.

    Parameters
    ----------
    history : dict
        Training history returned by train_model().
    """
    epochs = range(1, len(history["train_loss"])+1)
    plt.figure(figsize=(6,4))
    plt.plot(epochs, history["train_loss"], label="Training")
    plt.plot(epochs, history["validation_loss"], label="Validation")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training and Validation Loss")
    plt.grid(True)
    plt.legend()
    if save_path is not None:            
        save_path.parent.mkdir(
        parents=True,
        exist_ok=True
        )
    if save_path:
        plt.savefig(
            save_path,
            dpi=300,
            bbox_inches="tight"
        )
    plt.show()


def plot_accuracy_history(history, save_path=None):
    """
    Plot training and validation accuracy over epochs.

    Parameters
    ----------
    history : dict
        Training history returned by train_model().
    """
    epochs = range(1, len(history["train_accuracy"])+1)
    plt.figure(figsize=(6,4))
    plt.plot(epochs, history["train_accuracy"], label="Training")
    plt.plot(epochs, history["validation_accuracy"], label="Validation")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.title("Training and Validation Accuracy")
    plt.grid(True)
    plt.legend()
    if save_path is not None:            
        save_path.parent.mkdir(
        parents=True,
        exist_ok=True
        )
    if save_path:
        plt.savefig(
            save_path,
            dpi=300,
            bbox_inches="tight"
        )
    plt.show()
