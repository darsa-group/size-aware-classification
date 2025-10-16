import pandas as pd
import matplotlib.pyplot as plt
import os
import numpy as np


EXPERIMENT_CSV = 'H:/dlearning-experiment/multi-architecture/experiment_parameters.csv'
BASE_RESULTS_BASE = 'H:/dlearning-experiment/multi-architecture/results'
OUTPUT_DIR = 'H:/dlearning-experiment/multi-architecture/plots'

os.makedirs(OUTPUT_DIR, exist_ok=True)

df = pd.read_csv(EXPERIMENT_CSV, dtype={'subset_size': str})

model_results = {}

for index, row in df.iterrows():
    subset_size = row['subset_size']
    batch_size = row['batch_size']
    learning_rate = row['learning_rate']
    model_type = row['model_type']

    EXPERIMENT = f"{model_type}_{subset_size}_BS_{batch_size}_LR_{learning_rate}"
    RESULTS_CSV = f'{BASE_RESULTS_BASE}/{model_type}/{subset_size}/{EXPERIMENT}/test/results.csv'

    if os.path.exists(RESULTS_CSV):
        results_df = pd.read_csv(RESULTS_CSV)

        # Extract accuracies
        resnet_accuracy = results_df['Accuracy ResNet'].values[0]
        corrected_accuracy = results_df['Accuracy Corrected'].values[0]
        t_corrected_accuracy = results_df['Accuracy Corrected T-Softmax'].values[0]

        # Initialize dictionary for this model type
        if model_type not in model_results:
            model_results[model_type] = {
                'subset_sizes': [],
                'resnet': [],
                'corrected': [],
                't_corrected': []
            }

        # Store results
        model_results[model_type]['subset_sizes'].append(float(subset_size))
        model_results[model_type]['resnet'].append(resnet_accuracy)
        model_results[model_type]['corrected'].append(corrected_accuracy)
        model_results[model_type]['t_corrected'].append(t_corrected_accuracy)

    else:
        print(f"Missing: {RESULTS_CSV}")


# Combined Plot: Difference (Corrected − Standard)
plt.figure(figsize=(10, 6))

for model_type, results in model_results.items():
    # Sort by subset size for consistent x-axis
    subset_sizes, resnet_acc, corrected_acc = zip(
        *sorted(
            zip(results['subset_sizes'], results['resnet'], results['corrected']),
            key=lambda x: x[0]
        )
    )

    # Compute difference
    diff = np.array(corrected_acc) - np.array(resnet_acc)

    # Plot difference line
    plt.plot(
        subset_sizes,
        diff,
        marker='o',
        label=f'{model_type} (Size-aware - Baseline)'
    )
# Aesthetics
plt.axhline(0, color='gray', linestyle='--', linewidth=1)
plt.xlabel('Subset Size')
plt.ylabel('Accuracy Difference (Corrected − Standard) [%]')
plt.title('Accuracy Gain from Size-Aware Correction per Architecture')
plt.grid(True, linestyle='--', linewidth=0.5)
plt.legend()
plt.tight_layout()

# Save combined plot
diff_png = os.path.join(OUTPUT_DIR, f'all_models_corrected_minus_resnet_diff_BS_{batch_size}.png')
diff_svg = os.path.join(OUTPUT_DIR, f'all_models_corrected_minus_resnet_diff_BS_{batch_size}.svg')
plt.savefig(diff_png)
plt.savefig(diff_svg)
plt.show()

print(f"Difference plot saved to: {diff_png}")

plt.figure(figsize=(10, 6))

for model_type, results in model_results.items():
    # Sort by subset size
    subset_sizes, resnet_acc, corrected_acc, t_corrected_acc = zip(
        *sorted(
            zip(results['subset_sizes'], results['resnet'], results['corrected'], results['t_corrected']),
            key=lambda x: x[0]
        )
    )

    # Plot all three accuracy lines for each model type
    plt.plot(subset_sizes, resnet_acc, marker='o', linestyle='-', label=f'{model_type} - Standard')
    plt.plot(subset_sizes, corrected_acc, marker='s', linestyle='--', label=f'{model_type} - Corrected')
    plt.plot(subset_sizes, t_corrected_acc, marker='^', linestyle='-.', label=f'{model_type} - T-Softmax')

# Aesthetics
plt.xlabel('Subset Size')
plt.ylabel('Accuracy')
plt.ylim(0, 1)
plt.title('Absolute Accuracy Comparison Across Models')
plt.grid(True, linestyle='--', linewidth=0.5)
plt.legend(ncol=2, fontsize=8)
plt.tight_layout()

# Save combined plot
abs_png = os.path.join(OUTPUT_DIR, f'all_models_absolute_accuracy_BS_{batch_size}.png')
abs_svg = os.path.join(OUTPUT_DIR, f'all_models_absolute_accuracy_BS_{batch_size}.svg')
plt.savefig(abs_png)
plt.savefig(abs_svg)
plt.show()

print(f"Absolute accuracy plot saved to: {abs_png}")

