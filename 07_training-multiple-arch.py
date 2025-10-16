import os
import csv
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from torch.optim.lr_scheduler import StepLR
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss
import matplotlib.pyplot as plt
from torchvision.models import (
    resnet50, ResNet50_Weights,
    vit_b_16, ViT_B_16_Weights,
    resnet18, ResNet18_Weights
)


# THIS CODE IS FOR TRAINING MULTIPLE ARCHITECTURES: RESNET-18, RESNET-50, ViT-B16


# DEFINING DEVICE
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)


# EXPERIMENT INFORMATION
csv_file_path = 'H:/dlearning-experiment/multi-architecture/experiment_parameters.csv'
df = pd.read_csv(csv_file_path, dtype={'subset_size': str})


for index, row in df.iterrows():
    subset_size = row['subset_size']
    batch_size = row['batch_size']
    learning_rate = row['learning_rate']
    model_type = row['model_type']

    # DATA DIRECTORY INFORMATION
    DATA_DIR = f'H:/dlearning-experiment/balanced/subsets/{subset_size}'
    EXPERIMENT = f"{model_type}_{subset_size}_BS_{batch_size}_LR_{learning_rate}"
    TRAIN_DIR = os.path.join(DATA_DIR, "train")
    VAL_DIR = os.path.join(DATA_DIR, "val")

    print(f"Running experiment: {EXPERIMENT}")
    print(f"Using training directory: {TRAIN_DIR}")
    print(f"Using validation directory: {VAL_DIR}")

    # OUTPUT DIRECTORY
    OUTPUT_DIR = f'H:/dlearning-experiment/multi-architecture/results/{model_type}/{subset_size}/{EXPERIMENT}/output'
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # PREDICTIONS = os.path.join(OUTPUT_DIR, f"predictions_{EXPERIMENT}.csv")
    RESULTS_CSV = os.path.join(OUTPUT_DIR, f"results_{EXPERIMENT}.csv")
    HEADERS = "filename,predicted,label"

    # DEFINING CONSTANTS
    TARGET_SIZE = 224
    NUM_CLASSES = len(os.listdir(TRAIN_DIR))
    N_EPOCHS = 1000
    MEAN = 0.5
    STD = 0.5
    BATCH_SIZE = batch_size
    LR = learning_rate

    # RANDOM SEED FOR REPRODUCIBILITY
    seed = 42
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # EARLY STOPPING
    PATIENCE = 100
    best_val_loss = float('inf')
    counter = 0

    # LISTS NEEDED
    train_losses = []
    train_accuracies = []
    val_losses = []
    val_accuracies = []
    true_labels_all = []
    predicted_labels_all = []

    print(f"Selected model: {model_type}")


    if model_type.lower() == "resnet50":
        model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V1)
        model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)

    elif model_type.lower() == "resnet18":
        model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)

    elif model_type.lower() == "vitb16":
        model = vit_b_16(weights=ViT_B_16_Weights.IMAGENET1K_V1)
        # torchvision ViT: classifier head often at model.heads.head
        model.heads.head = nn.Linear(model.heads.head.in_features, NUM_CLASSES)
        TARGET_SIZE = 224

    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    model = model.to(device)

    val_transform = transforms.Compose([transforms.Resize((TARGET_SIZE, TARGET_SIZE)), transforms.ToTensor()])

    train_transform = transforms.Compose([
        transforms.Resize((TARGET_SIZE, TARGET_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation([0, 90]),
        transforms.RandomRotation([180, 270]),
        transforms.ToTensor(),
        # transforms.Normalize((MEAN, MEAN, MEAN), (STD, STD, STD))
    ])

    # Creating train/validation set and loader
    train_set = ImageFolder(root=TRAIN_DIR, transform=train_transform, )
    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, drop_last=True)
    print(f"Number of training samples: {len(train_set)}")

    val_set = ImageFolder(root=VAL_DIR, transform=val_transform)
    val_loader = DataLoader(val_set, batch_size=1, shuffle=False, num_workers=0, drop_last=False)
    print(f"Number of validation samples: {len(val_set)}")

    # Set the model into training mode
    model.train()

    # Defining loss function and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=LR, momentum=0.9, weight_decay=1e-4)
    scheduler = StepLR(optimizer, step_size=1, gamma=0.95)

    best_validation_loss = float('inf')  # Initialize best loss to infinity
    best_model_save_path = None

    # Training loop
    for epoch in range(N_EPOCHS):
        total_correct = 0
        total_samples = 0
        total_loss = 0.0

        # Training phase
        for batch_idx, (inputs, labels) in enumerate(train_loader):
            # inputs = {key: value.to(device) for key, value in inputs.items()}
            inputs = inputs.to(device)
            labels = labels.to(device
                               )
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            _, predicted = torch.max(outputs, 1)
            total_correct += (predicted == labels).sum().item()
            total_samples += labels.size(0)
            total_loss += loss.item()

            accuracy = total_correct / total_samples
            average_loss = total_loss / (batch_idx + 1)

            print(
                f"Epoch {epoch + 1}/{N_EPOCHS}, Batch {batch_idx + 1}/{len(train_loader)}, Loss: {loss.item():.4f}, Accuracy: {accuracy * 100:.2f}%")

        average_accuracy = total_correct / total_samples

        print(
            f"Epoch {epoch + 1}/{N_EPOCHS}, Average Loss: {average_loss:.4f}, Average Accuracy: {average_accuracy * 100:.2f}%")

        train_losses.append(average_loss)
        train_accuracies.append(average_accuracy)

        scheduler.step()  # Uncomment if you want to use the scheduler

        # Validation phase
        model.eval()
        # true_labels_epoch50 = []
        all_logits = []
        all_labels = []

        with torch.no_grad():
            val_loss_sum = 0
            val_correct = 0
            val_total = 0

            for val_inputs, val_labels in val_loader:
                # val_inputs = {key: value.to(device) for key, value in val_inputs.items()}
                val_inputs = val_inputs.to(device)
                val_labels = val_labels.to(device)
                val_outputs = model(val_inputs)
                val_loss = criterion(val_outputs, val_labels)

                _, val_predicted = torch.max(val_outputs, 1)
                val_correct += (val_predicted == val_labels).sum().item()
                val_total += val_labels.size(0)

                val_loss_sum += val_loss.item()

                # Save for temperature scaling
                all_logits.append(val_outputs.cpu())
                all_labels.append(val_labels.cpu())

            val_accuracy = val_correct / val_total
            avg_val_loss = val_loss_sum / len(val_loader)

            print(
                f"Epoch {epoch + 1}/{N_EPOCHS}, Validation Loss: {avg_val_loss:.4f}, Validation Accuracy: {val_accuracy * 100:.2f}%")

            val_losses.append(avg_val_loss)
            val_accuracies.append(val_accuracy)

            # Check if we have a new best validation loss
            if avg_val_loss < best_val_loss:
                # Remove the previous best model if it exists
                if best_model_save_path is not None and os.path.exists(best_model_save_path):
                    os.remove(best_model_save_path)  # Remove the previous best model

                counter = 0

                # Save the current model as the best model
                best_val_loss = avg_val_loss
                best_model_save_path = os.path.join(OUTPUT_DIR, f"best_model_{EXPERIMENT}_epoch_{epoch + 1}.pth")
                torch.save(model.state_dict(), best_model_save_path)
                print(f"New best model saved to {best_model_save_path} with validation loss: {best_val_loss:.4f}")

            else:
                counter += 1

            if counter >= PATIENCE:
                print(f"Early stopping: No improvement in validation loss for {PATIENCE} epochs.")
                break

    # Function to apply temperature scaling
    def apply_temperature_scaling(logits, temperature):
        return torch.nn.functional.softmax(logits / temperature, dim=-1)

    # Function to calculate NLL
    def calculate_nll(logits, labels):
        logits = logits.cpu().numpy()
        labels = labels.cpu().numpy()
        return log_loss(labels, logits, labels=np.arange(NUM_CLASSES))

    # Grid Search for Temperature Scaling
    temperatures = np.linspace(0.1, 20.0, 1000)
    best_temperature = None
    best_nll = float('inf')  # ensuring that nll < best_nll is valid

    for temp in temperatures:
        # Apply temperature scaling to each batch of logits and concatenate
        scaled_logits = apply_temperature_scaling(torch.cat(all_logits), temp)  # merging the logits into a tensor
        # Concatenate all labels
        all_labels_cat = torch.cat(all_labels)  # similar to all_logits
        nll = calculate_nll(scaled_logits, all_labels_cat)
        print(f"Temperature: {temp:.2f}, NLL: {nll:.4f}")
        if nll < best_nll:
            best_nll = nll
            best_temperature = temp

    print(f"Best temperature: {best_temperature:.2f}")

    # Save training metrics to CSV at the end of training
    with open(RESULTS_CSV, 'w', newline='') as csvfile:
        fieldnames = ['epoch', 'training_loss', 'training_accuracy', 'validation_loss', 'validation_accuracy', 'best_temperature']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        for epoch, (train_loss, train_accuracy, val_loss, val_accuracy) in enumerate(
                zip(train_losses, train_accuracies, val_losses, val_accuracies), 1):
            writer.writerow({
                'epoch': epoch,
                'training_loss': train_loss,
                'training_accuracy': train_accuracy,
                'validation_loss': val_loss,
                'validation_accuracy': val_accuracy,
                'best_temperature': best_temperature
            })

    # Save model state dictionary
    model_save_path = os.path.join(OUTPUT_DIR, f"last-model_{EXPERIMENT}.pth")
    torch.save(model.state_dict(), model_save_path)
    print(f"Model saved to {model_save_path}.")

    # Plotting Training and Validation Loss
    plt.figure(figsize=(10, 4))
    plt.plot(range(1, len(train_losses) + 1), train_losses, label='Training Loss')
    plt.plot(range(1, len(val_losses) + 1), val_losses, label='Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.title('Training and Validation Loss')
    plt.legend()
    plt.tight_layout()
    loss_plot_file = os.path.join(OUTPUT_DIR, f"loss_plot_{EXPERIMENT}.png")
    plt.savefig(loss_plot_file)

    # Plotting Training and Validation Accuracy
    plt.figure(figsize=(10, 4))
    plt.plot(range(1, len(train_accuracies) + 1), train_accuracies, label='Training Accuracy')
    plt.plot(range(1, len(val_accuracies) + 1), val_accuracies, label='Validation Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.title('Training and Validation Accuracy')
    plt.legend()
    plt.tight_layout()
    accuracy_plot_file = os.path.join(OUTPUT_DIR, f"accuracy_plot_{EXPERIMENT}.png")
    plt.savefig(accuracy_plot_file)


