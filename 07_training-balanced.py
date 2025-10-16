import os
import csv
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
from torch.optim.lr_scheduler import StepLR
from torchvision.datasets.folder import default_loader, IMG_EXTENSIONS
from torchvision.models.resnet import ResNet18_Weights, BasicBlock, ResNet
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss
import matplotlib.pyplot as plt

# THIS CODE IS FOR RESNET-18 ONLY
# HERE YOU CAN CHOOSE WHICH MODEL TO TRAIN, A STANDARD RESNET OR A FEATURE-FUSED RESNET

# DEFINING DEVICE
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)


# EXPERIMENT INFORMATION
csv_file_path = 'D:/dlearning-experiment/balanced-fusion/experiment_parameters.csv'
df = pd.read_csv(csv_file_path, dtype={'subset_size': str})

for index, row in df.iterrows():
    subset_size = row['subset_size']
    batch_size = row['batch_size']
    learning_rate = row['learning_rate']

    # DATA DIRECTORY INFORMATION
    DATA_DIR = f'D:/dlearning-experiment/balanced-fusion/subsets/{subset_size}'
    EXPERIMENT = f"{subset_size}_BS_{batch_size}_LR_{learning_rate}"
    TRAIN_DIR = os.path.join(DATA_DIR, "train")
    VAL_DIR = os.path.join(DATA_DIR, "val")

    print(f"Running experiment: {EXPERIMENT}")
    print(f"Using training directory: {TRAIN_DIR}")
    print(f"Using validation directory: {VAL_DIR}")

    # OUTPUT DIRECTORY
    OUTPUT_DIR = f'D:/dlearning-experiment/balanced-fusion/results/{subset_size}/{EXPERIMENT}/output'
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

    # FUNCTIONS
    # Calculating Mean w and Mean h
    def extract_info(filename):
        _, w, h, npb, npa = filename.split("_")
        w = int(w)
        h = int(h)
        npb = int(npb)
        npa = int(npa.split(".")[0])  # Remove file extension
        return w, h, npb, npa

    # Function to calculate mean and standard deviation of width and height
    def calculate_mean_std_npb(directory):
        npb_list = []
        for root, dirs, files in os.walk(directory):
            for filename in files:
                if filename.endswith(tuple(IMG_EXTENSIONS)):  # Ensure it is an image file
                    _, _, npb, _ = extract_info(filename)
                    npb_list.append(npb)
        mean_npb = np.mean(npb_list)
        std_npb = np.std(npb_list)
        return mean_npb, std_npb

    MEAN_NPB, STD_NPB = calculate_mean_std_npb(TRAIN_DIR)

    # TRANSFORMATIONS
    val_transform = transforms.Compose(
        [transforms.ToTensor()])

    train_transform = transforms.Compose(
        [
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation([0, 90]),
            transforms.RandomRotation([180, 270]),
            transforms.ToTensor(),
            # transforms.Normalize((MEAN, MEAN, MEAN), (STD, STD, STD))
        ])

    # Defining the size-aware ResNet as "MyResNet"
    class MyResNet(ResNet):
        def _forward_impl(self, input):
            x = input["array"]
            npb = input["npb"]

            x = self.conv1(x)
            x = self.bn1(x)
            x = self.relu(x)
            x = self.maxpool(x)

            x = self.layer1(x)
            x = self.layer2(x)
            x = self.layer3(x)
            x = self.layer4(x)

            x = self.avgpool(x)
            x = torch.flatten(x, 1)
            npb = npb.reshape((x.shape[0], 1))
            x = torch.cat((x, npb), 1)
            x = self.fc(x)

            return x

    # Defining Original ResNet (without modifications)
    class ORResNet(ResNet):
        def _forward_impl(self, input):
            x = input["array"]
            # See note [TorchScript super()]
            x = self.conv1(x)
            x = self.bn1(x)
            x = self.relu(x)
            x = self.maxpool(x)

            x = self.layer1(x)
            x = self.layer2(x)
            x = self.layer3(x)
            x = self.layer4(x)

            x = self.avgpool(x)
            x = torch.flatten(x, 1)
            x = self.fc(x)

            return x

    # Defining a function to create my_resnet model
    def my_resnet(
            block,
            layers,
            weights,
            progress,
            original=True,
            **kwargs,
    ) -> MyResNet:
        # if weights is not None:
        #     _ovewrite_named_param(kwargs, "num_classes", len(weights.meta["categories"]))
        if original:
            model = ORResNet(block, layers, **kwargs)
        else:
            model = MyResNet(block, layers, **kwargs)

        if weights is not None:
            model.load_state_dict(weights.get_state_dict(progress=progress))

        return model

    def my_resnet18(*, original=True, weights=None, progress=True, **kwargs) -> MyResNet:
        weights = ResNet18_Weights.verify(weights)
        return my_resnet(BasicBlock, [2, 2, 2, 2], weights, progress, original=original, **kwargs)

    # Defining costume ImageFolder
    class MyImageFolder(ImageFolder):
        def __init__(
                self,
                root: str,
                transform=None,
                target_transform=None,
                mean_npb=MEAN_NPB,
                std_npb=STD_NPB,
                is_valid_file=None,
        ):
            super().__init__(
                root,
                transform=transform,
                target_transform=target_transform,
                is_valid_file=is_valid_file,
            )
            self.mean_npb = mean_npb
            self.std_npb = std_npb

        def __getitem__(self, index: int):
            path, target = self.samples[index]
            _, _, npb, _ = extract_info(os.path.basename(path))
            npb = int(npb)

            npb_norm = (npb - self.mean_npb) / self.std_npb
            npb_norm = torch.tensor(npb_norm, dtype=torch.float32)

            sample = self.loader(path)

            if self.transform is not None:
                sample = self.transform(sample)
            if self.target_transform is not None:
                target = self.target_transform(target)

            return {"npb": npb_norm, "array": sample}, target

    # Creating train/validation set and loader
    train_set = MyImageFolder(root=TRAIN_DIR, transform=train_transform, )
    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, drop_last=True)
    print(f"Number of training samples: {len(train_set)}")

    val_set = MyImageFolder(root=VAL_DIR, transform=val_transform)
    val_loader = DataLoader(val_set, batch_size=1, shuffle=False, num_workers=0, drop_last=False)
    print(f"Number of validation samples: {len(val_set)}")

    # Here we have a switch for "Original ResNet" and "MY ResNet" (size-aware)
    # If original=False, you are using "My ResNet"
    # Comment "model and model.fc" for the ResNet you are not using

    # model = my_resnet18(weights=ResNet18_Weights.IMAGENET1K_V1, original=True)
    # model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)

    model = my_resnet18(weights=ResNet18_Weights.IMAGENET1K_V1, original=False)
    model.fc = nn.Linear(model.fc.in_features + 1, NUM_CLASSES)

    model = model.to(device)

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
        # Adjust learning rate for each epoch
        # for param_group in optimizer.param_groups:
        #     param_group['lr'] = LR #  remove to use the scheduler

        total_correct = 0
        total_samples = 0
        total_loss = 0.0

        # for batch_idx, (inputs, labels) in enumerate(train_loader):
        #     p = 0 # from 0 to batch size/
        #     print(batch_idx)
        #     print(batch_size)
        #     first_image = inputs["array"][p]
        #     img = transforms.ToPILImage()(first_image)
        #     img.save(f"D:/to-del/{batch_idx}_{p}.png")
        #     img_a = np.array(img)
        #     print(img_a.shape)
        #     plt.imshow(img_a)
        # continue
        # exit

        # Training phase
        for batch_idx, (inputs, labels) in enumerate(train_loader):
            inputs = {key: value.to(device) for key, value in inputs.items()}
            labels = labels.to(device)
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
                val_inputs = {key: value.to(device) for key, value in val_inputs.items()}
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


    # To load the model later
    # model = MyResNet18(weights=None, original=False)
    # model.load_state_dict(torch.load('size_aware.pth'))

