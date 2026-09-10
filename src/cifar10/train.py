import torch
from cifar10.evaluate import evaluate_model

def train_one_epoch(model, train_loader, criterion, optimizer, device):
    """
    Train the model for one epoch.

    Returns
    -------
    float
        Average training loss for the epoch.
    float
        Training accuracy for the epoch.
    """
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in train_loader:
        # Move data to the same device as the model
        images, labels = images.to(device), labels.to(device)
        # Forward pass
        outputs = model(images)
        # Compute loss
        loss = criterion(outputs, labels)
        # Clear old gradients
        optimizer.zero_grad()
        # Backpropagation
        loss.backward()
        # Update weights
        optimizer.step()

        running_loss += loss.item()
        # Calculate accuracy
        predictions = outputs.argmax(dim=1)
        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    epoch_loss = running_loss / len(train_loader)
    epoch_accuracy = 100 * correct / total

    return epoch_loss, epoch_accuracy



def train_model(model, train_loader, validation_loader, criterion, optimizer, device, scheduler=None, epochs=20, patience=3, checkpoint_path=None):  #Add device later to allow cpu/gpu selection
    """
    Train the given model for multiple epochs.

     Returns
    -------
    dict
        Training history containing the average training loss for each epoch.
    """

    history = {
        "train_loss": [],
        "train_accuracy": [],
        "validation_loss": [],
        "validation_accuracy": []
    }

    best_validation_loss = float('inf')
    epochs_without_improvement = 0

    for epoch in range(epochs):
        # Train for one epoch
        train_loss, train_accuracy = train_one_epoch(model, train_loader, criterion, optimizer, device)
        history["train_loss"].append(train_loss)
        history["train_accuracy"].append(train_accuracy)

        # Evaluate on validation set
        validation_results = evaluate_model(model, validation_loader, criterion, device)
        history["validation_loss"].append(validation_results["loss"])
        history["validation_accuracy"].append(validation_results["accuracy"])

        # Update learning rate scheduler if provided
        current_lr = optimizer.param_groups[0]["lr"]
        if scheduler is not None:
            scheduler.step(validation_results["loss"])
            next_lr = optimizer.param_groups[0]["lr"]

        # Print epoch results
        print(
            f"Epoch {epoch+1}/{epochs} || "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Accuracy: {train_accuracy:.2f}% || "
            f"Validation Loss: {validation_results['loss']:.4f} | "
            f"Validation Accuracy: {validation_results['accuracy']:.2f}% || "
            f"Learning Rate: {current_lr:.6f}"
        )
        if next_lr != current_lr:
            print(f"Learning rate reduced to {next_lr}")

        # Early stopping logic
        current_validation_loss = validation_results["loss"]
        if current_validation_loss < best_validation_loss:
            best_validation_loss = current_validation_loss
            epochs_without_improvement = 0
            if checkpoint_path is not None:            
                checkpoint_path.parent.mkdir(parents=True,exist_ok=True)
                #torch.save(model.state_dict(), checkpoint_path)  # Save the best model
                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "epoch": epoch,
                        "validation_loss": best_validation_loss,
                    },checkpoint_path)
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                print(f"Early stopping triggered after {epoch+1} epochs.")
                print(f"Best Validation Loss: {best_validation_loss:.4f}")
                print("Best model checkpoint saved" if checkpoint_path is not None else "No checkpoint path provided.")
                break

    print("Training complete!")

    return history