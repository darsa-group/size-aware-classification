import matplotlib.pyplot as plt
import os
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
import scipy.stats as stats
import statsmodels.api as sm
import statsmodels.formula.api as smf
import pandas as pd

experiment_csv = 'D:/dlearning-experiment/imbalanced/experiment_parameters.csv'
df = pd.read_csv(experiment_csv, dtype={'subset_size': str})

# def calculate_entropy(row):
#     subset_values = list(map(int, row['subset_size'].split('_')))
#
#     p = np.array(subset_values) / np.sum(subset_values)
#
#     return -np.sum(p * np.log2(p[p > 0]))

# Function to calculate entropy
# def calculate_entropy(row):
#     # Extract values from columns V1 to V65
#     values = row[['V1', 'V2', 'V3', 'V4', 'V5', 'V6', 'V7', 'V8', 'V9', 'V10',
#                   'V11', 'V12', 'V13', 'V14', 'V15', 'V16', 'V17', 'V18', 'V19', 'V20',
#                   'V21', 'V22', 'V23', 'V24', 'V25', 'V26', 'V27', 'V28', 'V29', 'V30',
#                   'V31', 'V32', 'V33', 'V34', 'V35', 'V36', 'V37', 'V38', 'V39', 'V40',
#                   'V41', 'V42', 'V43', 'V44', 'V45', 'V46', 'V47', 'V48', 'V49', 'V50',
#                   'V51', 'V52', 'V53', 'V54', 'V55', 'V56', 'V57', 'V58', 'V59', 'V60',
#                   'V61', 'V62', 'V63', 'V64', 'V65']].values
#     values = np.array(values, dtype=np.float64)  # Ensure numerical data
#
#     # Normalize to probabilities
#     p = values / np.sum(values)
#
#     # Calculate entropy, ignoring zero probabilities
#     return -np.sum(p * np.log2(p[p > 0]))


# df['Entropy'] = df.apply(calculate_entropy, axis=1).round(3)

entropies = df['entropy']

df['Log Entropy'] = entropies

df.to_csv(experiment_csv, index=False)


# Lists to store accuracies and log entropies
resnet_accuracies = []
corrected_accuracies = []
t_corrected_accuracies = []
log_entropies = df['Log Entropy']
macro_accuracies = []
micro_accuracies = []

# Loop through each row in the DataFrame
for index, row in df.iterrows():
    subset_size = row['subset_size']
    batch_size = 16  # Fixed batch size
    learning_rate = row['learning_rate']

    log_entropies = df['Log Entropy']

    experiment = f"{subset_size}_BS_{batch_size}_LR_{learning_rate}"
    results_csv = f'D:/dlearning-experiment/imbalanced/results/{subset_size}/{experiment}/test/accuracies-summary.csv'

    if os.path.exists(results_csv):
        results_df = pd.read_csv(results_csv)

        sumi_resnet = results_df['Sudo Micro Accuracy'].iloc[0]
        sumi_corrected = results_df['Sudo Micro Accuracy'].iloc[1]
        sumi_t_corrected = results_df['Sudo Micro Accuracy'].iloc[3]

        mi_resnet = results_df['Macro Accuracy'].iloc[0]
        mi_corrected = results_df['Macro Accuracy'].iloc[1]
        mi_t_corrected = results_df['Macro Accuracy'].iloc[3]

        # # Sudo Micro (MACRO)
        # resnet_accuracies.append(sumi_resnet)
        # corrected_accuracies.append(sumi_corrected)
        # t_corrected_accuracies.append(sumi_t_corrected)
        # # log_entropies.append(row['Log Entropy'])
        #
        # # # Micro
        resnet_accuracies.append(mi_resnet)
        corrected_accuracies.append(mi_corrected)
        t_corrected_accuracies.append(mi_t_corrected)
        # log_entropies.append(row['Log Entropy'])

plt.figure(figsize=(10, 6))
plt.scatter(log_entropies, resnet_accuracies, marker='o', label='ResNet', color='blue')
plt.scatter(log_entropies, corrected_accuracies, marker='o', label='Bayesian Corrected', color='orange')
plt.scatter(log_entropies, t_corrected_accuracies, marker='o', label='Bayesian Corrected with Temperature Scaling',
            color='green')


# Function to calculate the slope of the regression line
def calculate_slope(x, y):
    model = LinearRegression()
    x_reshaped = np.array(x).reshape(-1, 1)  # Reshape x for sklearn's LinearRegression
    model.fit(x_reshaped, y)  # Fit the linear regression model
    return model.coef_[0]  # Return the slope of the line


def plot_regression_curve(x, y, color, label):
    model = LinearRegression()
    x_reshaped = np.array(x).reshape(-1, 1)
    model.fit(x_reshaped, y)
    x_range = np.linspace(min(x), max(x), 100).reshape(-1, 1)
    y_pred = model.predict(x_range)
    plt.plot(x_range, y_pred, color=color, linestyle='--', label=f'{label} Regression')

    slope = model.coef_[0]  # Get the slope
    x_end = np.max(x_range)  # Maximum x value of the regression line
    y_end = model.predict(np.array([[x_end]]))  # Predict the corresponding y value for x_end

    # Display the slope near the end of the regression line
    plt.text(x_end, y_end, f'Slope: {slope:.3f}', color=color, fontsize=12, ha='left', va='bottom')


plot_regression_curve(log_entropies, resnet_accuracies, 'blue', 'ResNet')
plot_regression_curve(log_entropies, corrected_accuracies, 'orange', 'Bayesian Corrected')
plot_regression_curve(log_entropies, t_corrected_accuracies, 'green', 'Bayesian Corrected T-Softmax')

# Label the axes
plt.xlabel('Log of Entropy')
plt.ylabel('Accuracy')
plt.xticks(rotation=45)
plt.ylim(0, 1)
plt.legend()
plt.grid()

# Save the plot as PNG and SVG
plt.savefig(f'D:/dlearning-experiment/imbalanced/macro-accuracy_plot_BS_{batch_size}.png')
plt.savefig(f'D:/dlearning-experiment/imbalanced/macro-accuracy_plot_BS_{batch_size}.svg')
plt.show()

