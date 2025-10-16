import os
import glob
import numpy as np
import csv
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
import pandas as pd
from PIL import Image
import torchvision.transforms as transforms
from sklearn.metrics import confusion_matrix, accuracy_score
import seaborn as sns
from torchvision.models import (
    resnet50,
    vit_b_16,
    resnet18,
)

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

    print(f"Running experiment: {EXPERIMENT}")
    print(f"Using training directory: {TRAIN_DIR}")

    # OUTPUT DIRECTORY
    OUTPUT_DIR = f'H:/dlearning-experiment/multi-architecture/results/{model_type}/{subset_size}/{EXPERIMENT}/test'
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    MODEL_DIR = f'H:/dlearning-experiment/multi-architecture/results/{model_type}/{subset_size}/{EXPERIMENT}/output'

    # CSV file for results
    RESULTS_CSV = os.path.join(MODEL_DIR, f"results_{EXPERIMENT}.csv")

    # Output file path for statistics
    STAT_FILE = os.path.join(OUTPUT_DIR, "mean-sd-table.csv")

    species_npb = {}

    # Loop through species in TRAIN_DIR
    for species in os.listdir(TRAIN_DIR):
        species_dir = os.path.join(TRAIN_DIR, species)
        npb_values = []
        for image_file in os.listdir(species_dir):
            npb = int(image_file.split('_')[3])
            npb_values.append(npb)
        species_npb[species] = np.array(npb_values)

    # Write statistics to OUTPUT_FILE (mean-sd-table.csv)
    with open(STAT_FILE, mode='w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(["class", "species", "mean", "sd"])

        sorted_species = sorted(species_npb.keys())
        for class_number_index, species in enumerate(sorted_species):
            npb_values = species_npb[species] / 1000  # NPB VALUES IN KILO-PIXELS
            mean_npb_value = np.mean(npb_values)
            std_npb_value = np.std(npb_values)
            writer.writerow([class_number_index, species, mean_npb_value, std_npb_value])

    # TEST
    TEST_DIR = 'H:/dlearning-experiment/dataset/test'
    CLASS_STATS = pd.read_csv(STAT_FILE)

    # Count the number of images in each class in the TEST_DIR
    test_counts = {}
    for species in os.listdir(TEST_DIR):
        species_dir = os.path.join(TEST_DIR, species)
        test_counts[species] = len(os.listdir(species_dir))

    print("Number of images per class in the test dataset:")
    for species, count in test_counts.items():
        print(f"{species}: {count} images")

    model_path = glob.glob(os.path.join(MODEL_DIR, f"best_model_{EXPERIMENT}_epoch_*.pth"))[0]
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


    def get_model(architecture_name, num_classes=65):
        if architecture_name == 'resnet50':
            model = resnet50(weights=None)
            model.fc = nn.Linear(model.fc.in_features, num_classes)

        elif architecture_name == 'vitb16':
            model = vit_b_16(weights=None)
            if hasattr(model.heads, 'head'):
                model.heads.head = nn.Linear(model.heads.head.in_features, num_classes)
            else:
                model.heads = nn.Linear(model.heads.in_features, num_classes)

        elif architecture_name == 'resnet18':
            model = resnet18(weights=None)
            model.fc = nn.Linear(model.fc.in_features, num_classes)

        else:
            raise ValueError(f"Architecture '{architecture_name}' not supported.")

        return model

    # Load model using the dynamically created path
    MODEL = get_model(model_type, num_classes=65)
    MODEL.load_state_dict(torch.load(model_path, map_location=DEVICE))
    MODEL.to(DEVICE)
    MODEL.eval()

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ])

    species_names = sorted(os.listdir(TEST_DIR))
    species_to_index = {name: idx for idx, name in enumerate(species_names)}

    # EXTRACTING TEMPERATURE
    with open(RESULTS_CSV, mode='r') as csvfile:
        reader = csv.DictReader(csvfile)
        last_row = list(reader)[-1]  # Get the last row where the best temperature is saved
        best_temperature = float(last_row['best_temperature'])  # Convert the temperature to float

    print(f"Using best temperature: {best_temperature} for T-Softmax")

    # Define T-Softmax function that uses dynamic temperature
    def t_softmax(scores):
        scores = np.array(scores) / best_temperature
        exp_scores = np.exp(scores)
        softmax_scores = exp_scores / exp_scores.sum()
        return softmax_scores

    # Helper function to extract information from filename
    def extract_info(filename):
        _, w, h, npb, npa = filename.split("_")
        return int(w), int(h), int(npb), int(npa.split(".")[0])  # Remove file extension


    def calculate_likelihood(npb, means, sd_devs):
        npb = npb / 1000
        likelihoods = (1 / (sd_devs * np.sqrt(2 * np.pi))) * np.exp(-0.5 * ((npb - means) / sd_devs) ** 2)
        return likelihoods

    # Process images for evaluation
    image_filenames = []  # image filename
    true_labels = []
    resnet_predictions = []
    corrected_predictions = []
    t_softmax_predictions = []
    corrected_t_softmax_predictions = []
    scores_results = []  # raw scores
    softmax_results = []  # scores after softmax
    t_softmax_results = []  # scores after t softmax
    likelihood_results = []
    corrected_outputs = []
    corrected_t_softmax_outputs = []

    # Process each image in the TEST_DIR
    for species in os.listdir(TEST_DIR):
        species_dir = os.path.join(TEST_DIR, species)
        for image_name in os.listdir(species_dir):
            image_path = os.path.join(species_dir, image_name)

            image = Image.open(image_path)
            image = transform(image).unsqueeze(0)
            image = image.to(DEVICE)

            w, h, npb, npa = extract_info(image_name)

            ground_truth_class = species_to_index[species]

            with torch.no_grad():
                output = MODEL(image)
                scores = output.cpu().numpy().flatten()  # raw scores
                softmax_scores = F.softmax(output, dim=1).cpu().numpy().flatten()  # scores after softmax
                softmax_scores = np.log(softmax_scores)  # log of scores after softmax
                t_softmax_scores = t_softmax(scores)  # scores after t-softmax
                t_softmax_scores = np.log(t_softmax_scores)  # log of scores after t-softmax

            # Append results
            image_filenames.append(image_name)
            scores_results.append(scores)
            softmax_results.append(softmax_scores)
            t_softmax_results.append(t_softmax_scores)

            means = CLASS_STATS['mean'].values
            sd_devs = CLASS_STATS['sd'].values
            likelihood_vector = calculate_likelihood(npb, means, sd_devs)  # raw likelihood
            likelihood_vector = np.where(likelihood_vector == 0, 1e-10, likelihood_vector)  # Avoid log(0)
            likelihood_vector = np.log(likelihood_vector)  # log of raw likelihood
            # likelihood_vector /= likelihood_vector.sum()

            # Corrected output using softmax
            corrected_output = likelihood_vector + softmax_scores
            # corrected_output /= corrected_output.sum()

            # Corrected output using T-Softmax
            corrected_t_softmax_output = likelihood_vector + t_softmax_scores
            # corrected_t_softmax_output /= corrected_t_softmax_output.sum()

            corrected_prediction = np.argmax(corrected_output)
            t_softmax_prediction = np.argmax(t_softmax_scores)
            corrected_t_softmax_prediction = np.argmax(corrected_t_softmax_output)

            true_labels.append(ground_truth_class)
            resnet_predictions.append(np.argmax(softmax_scores))
            corrected_predictions.append(corrected_prediction)
            t_softmax_predictions.append(t_softmax_prediction)
            corrected_t_softmax_predictions.append(corrected_t_softmax_prediction)
            likelihood_results.append(likelihood_vector)
            corrected_outputs.append(corrected_output)
            corrected_t_softmax_outputs.append(corrected_t_softmax_output)

            # Accuracies
        accuracy_resnet = accuracy_score(true_labels, resnet_predictions)
        accuracy_corrected = accuracy_score(true_labels, corrected_predictions)
        accuracy_t_softmax = accuracy_score(true_labels, t_softmax_predictions)
        accuracy_corrected_t_softmax = accuracy_score(true_labels, corrected_t_softmax_predictions)

        print(f'Accuracy of ResNet: {accuracy_resnet:.4f}')
        print(f'Accuracy of Corrected: {accuracy_corrected:.4f}')
        print(f'Accuracy of T-Softmax: {accuracy_t_softmax:.4f}')
        print(f'Accuracy of Corrected T-Softmax: {accuracy_corrected_t_softmax:.4f}')

        # Confusion matrices
        conf_matrix_resnet = confusion_matrix(true_labels, resnet_predictions, labels=range(65))
        conf_matrix_corrected = confusion_matrix(true_labels, corrected_predictions, labels=range(65))
        conf_matrix_t_softmax = confusion_matrix(true_labels, t_softmax_predictions, labels=range(65))
        conf_matrix_corrected_t_softmax = confusion_matrix(true_labels, corrected_t_softmax_predictions,
                                                           labels=range(65))

        # Save confusion matrices
        pd.DataFrame(conf_matrix_resnet, index=range(65), columns=range(65)).to_csv(
            f'{OUTPUT_DIR}/conf_matrix_resnet.csv')
        pd.DataFrame(conf_matrix_corrected, index=range(65), columns=range(65)).to_csv(
            f'{OUTPUT_DIR}/conf_matrix_corrected.csv')
        pd.DataFrame(conf_matrix_t_softmax, index=range(65), columns=range(65)).to_csv(
            f'{OUTPUT_DIR}/conf_matrix_t_softmax.csv')
        pd.DataFrame(conf_matrix_corrected_t_softmax, index=range(65), columns=range(65)).to_csv(
            f'{OUTPUT_DIR}/conf_matrix_corrected_t_softmax.csv')  # Added for corrected T-Softmax

        # Plot confusion matrices
        def plot_confusion_matrix(cm, class_names, title='Confusion Matrix', accuracy=None):
            plt.figure(figsize=(8, 6))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
            plt.title(f'{title}\nAccuracy: {accuracy:.4f}' if accuracy is not None else title)
            plt.xlabel('Predicted Label')
            plt.ylabel('True Label')
            plt.savefig(f'{OUTPUT_DIR}/{title.lower().replace(" ", "_")}.png')
            plt.savefig(f'{OUTPUT_DIR}/{title.lower().replace(" ", "_")}.svg')
            plt.clf()


        plot_confusion_matrix(conf_matrix_resnet, range(65), 'Confusion Matrix - ResNet', accuracy_resnet)
        plot_confusion_matrix(conf_matrix_corrected, range(65), 'Confusion Matrix - Corrected', accuracy_corrected)
        plot_confusion_matrix(conf_matrix_t_softmax, range(65), 'Confusion Matrix - T-Softmax', accuracy_t_softmax)
        plot_confusion_matrix(conf_matrix_corrected_t_softmax, range(65), 'Confusion Matrix - Corrected T-Softmax',
                              accuracy_corrected_t_softmax)

        # Save results to CSV
        results_df = pd.DataFrame({
            'Image Filename': image_filenames,
            'Ground Truth Class': true_labels,
            'ResNet Predicted Class': resnet_predictions,
            'Corrected Prediction': corrected_predictions,
            'T-Softmax Prediction': t_softmax_predictions,
            'Corrected T-Softmax Prediction': corrected_t_softmax_predictions,
            'Logits': [','.join(map(str, logit)) for logit in scores_results],
            'Softmax': [','.join(map(str, softmax)) for softmax in softmax_results],
            'T-Softmax': [','.join(map(str, t_softmax)) for t_softmax in t_softmax_results],
            'Likelihood': [','.join(map(str, likelihood)) for likelihood in likelihood_results],
            'Corrected Output': [','.join(map(str, corrected)) for corrected in corrected_outputs],
            'Corrected T-Softmax Output': [','.join(map(str, corrected_t_softmax)) for corrected_t_softmax in
                                           corrected_t_softmax_outputs],
            'Accuracy ResNet': accuracy_resnet,
            'Accuracy Corrected': accuracy_corrected,
            'Accuracy Corrected T-Softmax': accuracy_corrected_t_softmax
        })

        results_df.to_csv(f'{OUTPUT_DIR}/results.csv', index=False)

