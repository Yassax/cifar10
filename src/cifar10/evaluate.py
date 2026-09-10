import torch

def evaluate_model(model, data_loader, criterion, device, return_predictions=False, return_wrong_predictions=False):
    """
    Evaluate a trained PyTorch model.

    Parameters
    ----------
    model : nn.Module
        Trained neural network.
    data_loader : DataLoader
        Dataset loader for evaluation.
    criterion : nn.Module
        Loss function.
    return_predictions : bool, optional
        Whether to return predictions, by default False.
    return_wrong_predictions : bool, optional
        Whether to return wrong predictions, by default False.

    Returns
    -------
    dict
        Evaluation results
    """
    model.eval()

    running_loss = 0.0
    correct = 0
    total = 0

    if return_predictions:
        all_predictions = []
        all_labels = []

    if return_wrong_predictions:
        wrong_predictions = []


    with torch.no_grad():
        for images, labels in data_loader:
            images, labels = images.to(device), labels.to(device)  # Move data to the same device as the model
            outputs = model(images)

            # Compute loss
            loss = criterion(outputs, labels)
            running_loss += loss.item()

            predictions = outputs.argmax(dim=1)

            # Optional storage for confusion matrix
            if return_predictions:
                all_predictions.extend(predictions.tolist())
                all_labels.extend(labels.tolist())

            # Optional storage for wrong predictions
            if return_wrong_predictions:
                for image, prediction, label in zip(images, predictions, labels):
                    if prediction != label:
                        wrong_predictions.append(
                            {
                                "image": image.cpu(), # Move image to CPU for visualization
                                "prediction": prediction.item(),
                                "label": label.item()
                            }
                        )

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    loss = running_loss / len(data_loader)
    accuracy = 100 * correct / total

    results = {
        "loss": loss,
        "accuracy": accuracy
    }

    if return_predictions:
        results["predictions"] = all_predictions
        results["labels"] = all_labels

    if return_wrong_predictions:
        results["wrong_predictions"] = wrong_predictions


    return results