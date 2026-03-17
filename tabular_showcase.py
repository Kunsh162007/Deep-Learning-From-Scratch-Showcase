import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import fetch_covtype
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, roc_curve, auc
import os
from itertools import cycle

# Import custom architectures
from perceptron import Perceptron
from mlp import CustomMLP

plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("muted")

COVER_TYPES = [
    'Spruce/Fir', 'Lodgepole Pine', 'Ponderosa Pine', 
    'Cottonwood/Willow', 'Aspen', 'Douglas-fir', 'Krummholz'
]

def load_tabular_data(n_samples=50000):
    print(f"Downloading massive Forest Covertype dataset (using {n_samples} random rows)...")
    try:
        covtype = fetch_covtype()
        X, y = covtype.data, covtype.target
        y = y - 1  # Shift to 0-6
        indices = np.random.choice(len(X), n_samples, replace=False)
        return X[indices], y[indices], covtype.feature_names
    except Exception as e:
        print(f"Failed to fetch dataset. Err: {e}")
        return None, None, None

def plot_feature_correlation(X_train, feature_names, filename="plots/01_feature_correlation.png"):
    print("Generating Tabular Feature Correlation Heatmap...")
    continuous_X = X_train[:, :10] # First 10 features are continuous
    clean_names = [name.replace('_', ' ').title() for name in feature_names[:10]]
    corr = pd.DataFrame(continuous_X, columns=clean_names).corr()
    
    plt.figure(figsize=(12, 10))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, cmap='coolwarm', vmax=1.0, vmin=-1.0, center=0,
                square=True, linewidths=.5, cbar_kws={"shrink": .8}, annot=True, 
                fmt=".2f", annot_kws={"size": 10, "weight": "bold"})
    plt.title("Diagnostics: The Complexity of Real-World Tabular Data", fontsize=18, fontweight='black', pad=20)
    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.close()

def plot_learning_curves(perc_errors, mlp_loss, filename="plots/02_learning_curves.png"):
    print("Generating Comparative Learning Curves...")
    fig, ax1 = plt.subplots(figsize=(12, 7))

    ax1.set_xlabel('Training Epochs', fontsize=14, fontweight='bold')
    ax1.set_ylabel('Custom MLP: Cross-Entropy Loss (Mini-Batch)', color='#9b59b6', fontsize=14, fontweight='bold')
    ax1.plot(mlp_loss, color='#9b59b6', linewidth=3, label='Deep Learning Opt. (ReLU + Mini-Batch)')
    ax1.tick_params(axis='y', labelcolor='#9b59b6')
    ax1.grid(True, alpha=0.3)
    
    ax2 = ax1.twinx()  
    ax2.set_ylabel('Perceptron: Average Class Misclassifications', color='#e74c3c', fontsize=14, fontweight='bold')
    ax2.plot(np.mean(perc_errors, axis=0), color='#e74c3c', linewidth=2, linestyle='--', alpha=0.7, label='Linear Baseline (Batched Errors)')
    ax2.tick_params(axis='y', labelcolor='#e74c3c')
    ax2.grid(False) 

    plt.title('Algorithm Convergence on 54-Dimensional Database', fontsize=18, fontweight='black', pad=20)
    lines_1, labels_1 = ax1.get_legend_handles_labels()
    lines_2, labels_2 = ax2.get_legend_handles_labels()
    ax1.legend(lines_1 + lines_2, labels_1 + labels_2, loc='upper right', frameon=True, fontsize=12)
    fig.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.close()

def plot_side_by_side_confusion(y_true, perc_preds, mlp_preds, filename="plots/03_confusion_comparison.png"):
    print("Generating Side-by-Side Confusion Matrices...")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(22, 9))
    
    sns.heatmap(confusion_matrix(y_true, perc_preds), annot=True, fmt='d', cmap='Oranges', ax=ax1, 
                xticklabels=COVER_TYPES, yticklabels=COVER_TYPES, annot_kws={"size": 12, "weight": "bold"})
    ax1.set_title('Linear Perceptron (High Error Bleed)', fontsize=18, fontweight='bold', pad=15)
    ax1.tick_params(axis='x', rotation=45)
    
    sns.heatmap(confusion_matrix(y_true, mlp_preds), annot=True, fmt='d', cmap='Greens', ax=ax2,
                xticklabels=COVER_TYPES, yticklabels=COVER_TYPES, annot_kws={"size": 12, "weight": "bold"})
    ax2.set_title('Custom Multi-Layer Perceptron (Sharper Diagnonal)', fontsize=18, fontweight='bold', pad=15)
    ax2.tick_params(axis='x', rotation=45)
    
    plt.suptitle("Where do Linear Algorithms Fail on Tabular Data?", fontsize=24, fontweight='black', y=1.05)
    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.close()

def plot_accuracy_showdown(perc_acc, mlp_acc, filename="plots/04_accuracy_showdown.png"):
    print("Generating Accuracy Showdown Graphic...")
    models = ['Baseline Perceptron\n(Linear Classifier)', 'Custom MLP\n(Deep Learning)']
    accuracies = [perc_acc * 100, mlp_acc * 100]
    
    plt.figure(figsize=(9, 7))
    bars = plt.bar(models, accuracies, color=['#e67e22', '#2ecc71'], width=0.5, edgecolor='#2c3e50', linewidth=2, zorder=3)
    plt.grid(axis='y', linestyle='--', alpha=0.7, zorder=0)
    
    for bar in bars:
        plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.0, f'{bar.get_height():.1f}%', 
                 ha='center', va='bottom', fontsize=20, fontweight='black', color='#2c3e50')
                 
    diff = accuracies[1] - accuracies[0]
    plt.annotate(f"+{diff:.1f}% Absolute Gain!", xy=(1, accuracies[1]), xycoords='data',
                 xytext=(0.5, accuracies[1] + 8), textcoords='data',
                 arrowprops=dict(facecolor='#2c3e50', shrink=0.05, width=2, headwidth=10),
                 ha='center', fontsize=16, fontweight='bold', color='#16a085',
                 bbox=dict(boxstyle="round,pad=0.5", fc="#ecf0f1", ec="#16a085", lw=2))

    plt.title('Test Set Generalization Showdown\n(54-Feature Tabular Database)', fontsize=20, fontweight='black', pad=20)
    plt.ylabel('Test Accuracy Percentage', fontsize=14, fontweight='bold')
    plt.ylim(0, 100)
    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.close()

def plot_classification_report(y_true, y_pred, filename="plots/05_classification_report.png"):
    """Generates a stunning heatmap of Precision, Recall, and F1-Scores."""
    print("Generating Classification Report Heatmap...")
    report = classification_report(y_true, y_pred, target_names=COVER_TYPES, output_dict=True)
    
    # Extract only the class rows (drop accuracy, macro avg, weighted avg)
    df_report = pd.DataFrame(report).transpose().iloc[:-3, :-1] # Exclude 'support' col
    
    plt.figure(figsize=(10, 6))
    sns.heatmap(df_report, annot=True, cmap='YlGnBu', fmt=".3f", 
                linewidths=1, annot_kws={"size": 14, "weight": "bold"})
    plt.title("Advanced Analytics: Deep Learning Classification Report", fontsize=18, fontweight='black', pad=20)
    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.close()

def plot_multiclass_roc(y_test, mlp_probas, filename="plots/06_roc_curves.png"):
    """Generates ROC curves for the Multi-Layer Perceptron (One-vs-Rest formulation)."""
    print("Generating Multi-Class ROC AUC Curves...")
    
    # Binarize the output for multi-class ROC calculation
    y_test_bin = label_binarize(y_test, classes=range(7))
    n_classes = y_test_bin.shape[1]

    plt.figure(figsize=(10, 8))
    colors = cycle(['aqua', 'darkorange', 'cornflowerblue', 'green', 'red', 'purple', 'brown'])
    
    for i, color in zip(range(n_classes), colors):
        fpr, tpr, _ = roc_curve(y_test_bin[:, i], mlp_probas[:, i])
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, color=color, lw=2,
                 label=f'ROC curve of {COVER_TYPES[i]} (area = {roc_auc:.2f})')

    plt.plot([0, 1], [0, 1], 'k--', lw=2)
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate (FPR)', fontsize=14, fontweight='bold')
    plt.ylabel('True Positive Rate (TPR)', fontsize=14, fontweight='bold')
    plt.title('Probabilistic Confidence: Multi-Class ROC Curves (MLP)', fontsize=18, fontweight='black', pad=20)
    plt.legend(loc="lower right", fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.close()


def main():
    os.makedirs('plots', exist_ok=True)
    
    X, y, feature_names = load_tabular_data(n_samples=50000)
    if X is None: return
        
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    plot_feature_correlation(X_train_scaled, feature_names)

    # Base Perceptron
    print("\n[Stage 1] Training Multi-Class Perceptron baseline (using subset for speed)...")
    num_classes = 7
    # For the linear baseline, a subset is sufficient to show the performance gap
    X_train_perc = X_train_scaled[:5000]
    y_train_perc = y_train[:5000]
    
    perc_weights, perc_biases = np.zeros((num_classes, X_train_scaled.shape[1])), np.zeros(num_classes)
    perc_all_errors = []
    
    for c in range(num_classes):
        p = Perceptron(learning_rate=0.01, n_iter=100) # Reduce iter for baseline
        p.fit(X_train_perc, np.where(y_train_perc == c, 1, 0))
        perc_weights[c] = p.weights
        perc_biases[c] = p.bias
        perc_all_errors.append(p.errors_)
        
    perc_scores = np.dot(X_test_scaled, perc_weights.T) + perc_biases
    perc_predictions = np.argmax(perc_scores, axis=1)
    perc_accuracy = accuracy_score(y_test, perc_predictions)

    # Advanced MLP
    print("\n[Stage 2] Training Upgraded Multi-Layer Perceptron (ReLU + Mini-Batch)...")
    y_train_one_hot = np.eye(num_classes)[y_train]
    
    # Upgraded arch: 54 -> 128 (ReLU) -> 7 (Softmax)
    # Using L2 Reg (0.001) and Mini-Batches (128)
    mlp = CustomMLP(input_size=54, hidden_size=128, output_size=7, 
                    learning_rate=0.05, n_iter=150, batch_size=128, l2_lambda=0.001)
                    
    mlp.fit(X_train_scaled, y_train_one_hot)
    
    mlp_probas = mlp.predict_proba(X_test_scaled) # Probabilities needed for ROC
    mlp_predictions = np.argmax(mlp_probas, axis=1)
    mlp_accuracy = accuracy_score(y_test, mlp_predictions)

    print(f"\n==== FINAL RESULTS ====")
    print(f"Perceptron: {perc_accuracy*100:.1f}%")
    print(f"Upgraded Custom MLP: {mlp_accuracy*100:.1f}%\n")

    # Output Visuals
    plot_learning_curves(perc_all_errors, mlp.loss_history_)
    plot_side_by_side_confusion(y_test, perc_predictions, mlp_predictions)
    plot_accuracy_showdown(perc_accuracy, mlp_accuracy)
    
    # Advanced Analytical Plots
    plot_classification_report(y_test, mlp_predictions)
    plot_multiclass_roc(y_test, mlp_probas)

    print("All 6 premium LinkedIn analytical visualizations successfully generated to /plots!")

if __name__ == "__main__":
    main()
