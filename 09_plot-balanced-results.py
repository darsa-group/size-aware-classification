import pandas as pd
import matplotlib.pyplot as plt
import os
import numpy as np


# Input paths
EXPERIMENT_CSV = 'D:/dlearning-experiment/balanced/experiment_parameters.csv'
FUSED_RESULTS_BASE = 'D:/dlearning-experiment/balanced-fusion/results'
BASE_RESULTS_BASE = 'D:/dlearning-experiment/balanced/results'

# Load experiment settings
df = pd.read_csv(EXPERIMENT_CSV, dtype={'subset_size': str})

# Store results
resnet_accuracies = []
corrected_accuracies = []
t_corrected_accuracies = []
fused_resnet_accuracies = []
subset_labels = []

# Loop through all experiments
for index, row in df.iterrows():
    subset_size = row['subset_size']
    batch_size = 16  # Hardcoded
    learning_rate = row['learning_rate']

    EXPERIMENT = f"{subset_size}_BS_{batch_size}_LR_{learning_rate}"
    RESULTS_CSV = f'{BASE_RESULTS_BASE}/{subset_size}/{EXPERIMENT}/test-2/results.csv'
    FUSED_RESULTS_CSV = f'{FUSED_RESULTS_BASE}/{subset_size}/{EXPERIMENT}/test/results.csv'

    if os.path.exists(RESULTS_CSV):
        results_df = pd.read_csv(RESULTS_CSV)

        resnet_accuracy = results_df['Accuracy ResNet'].values[0]
        corrected_accuracy = results_df['Accuracy Corrected'].values[0]
        t_corrected_accuracy = results_df['Accuracy Corrected T-Softmax'].values[0]

        resnet_accuracies.append(resnet_accuracy)
        corrected_accuracies.append(corrected_accuracy)
        t_corrected_accuracies.append(t_corrected_accuracy)
        subset_labels.append(float(subset_size))

        if os.path.exists(FUSED_RESULTS_CSV):
            fused_df = pd.read_csv(FUSED_RESULTS_CSV)
            fused_accuracy = fused_df['Accuracy ResNet'].values[0]
            fused_resnet_accuracies.append(fused_accuracy)
        else:
            fused_resnet_accuracies.append(np.nan)  # Handle missing data
    else:
        print(f"Missing: {RESULTS_CSV}")

# Convert to arrays
resnet_arr = np.array(resnet_accuracies)
corrected_arr = np.array(corrected_accuracies)
t_corrected_arr = np.array(t_corrected_accuracies)
fused_resnet_arr = np.array(fused_resnet_accuracies)

# Compute differences relative to ResNet
diff_resnet = resnet_arr - resnet_arr  # Zero baseline
diff_corrected = corrected_arr - resnet_arr
diff_t_corrected = t_corrected_arr - resnet_arr
diff_fused = fused_resnet_arr - resnet_arr

# Plotting
plt.figure(figsize=(10, 6))
plt.plot(subset_labels, diff_resnet, marker='o', label='ResNet (Baseline)', color='blue')
plt.plot(subset_labels, diff_corrected, marker='s', label='Bayesian Corrected - ResNet', color='orange')
plt.plot(subset_labels, diff_t_corrected, marker='D', label='Corrected + T-Scaling - ResNet', color='green')
plt.plot(subset_labels, diff_fused, marker='^', label='Fused ResNet - ResNet', color='purple')

plt.axhline(0, color='gray', linestyle='--', linewidth=1)

plt.xlabel('Subset Size')
plt.ylabel('Accuracy Difference vs ResNet')
plt.title(f'Accuracy Gains vs ResNet (Batch Size = {batch_size})')
plt.xticks(subset_labels)
plt.grid(True, linestyle='--', linewidth=0.5)
plt.legend()
plt.tight_layout()

# Save and show
plt.savefig(f'D:/dlearning-experiment/balanced/accuracy_diff_vs_resnet_BS_{batch_size}_with_fused.png')
plt.savefig(f'D:/dlearning-experiment/balanced/accuracy_diff_vs_resnet_BS_{batch_size}_with_fused.svg')
plt.show()
