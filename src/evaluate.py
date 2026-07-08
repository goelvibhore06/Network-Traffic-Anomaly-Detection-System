import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.metrics import confusion_matrix, roc_curve, auc

def plot_confusion_matrix(y_true, y_pred_prob, threshold=0.8):
    """Generates and saves a visual Confusion Matrix."""
    y_pred = (y_pred_prob > threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Benign', 'Anomaly'], 
                yticklabels=['Benign', 'Anomaly'])
    plt.title(f'Detection Confusion Matrix (Threshold={threshold})')
    plt.ylabel('Actual Traffic')
    plt.xlabel('Predicted Traffic')
    plt.tight_layout()
    plt.savefig('confusion_matrix.png')
    print("Saved confusion_matrix.png")
    plt.close()

def plot_feature_importance(xgb_model, feature_names):
    """Generates a bar chart of the top features used by XGBoost."""
    importance = xgb_model.feature_importances_
    # Get top 10 features
    indices = np.argsort(importance)[-10:]
    
    plt.figure(figsize=(8, 6))
    plt.title('Top 10 Network Flow Features (XGBoost)')
    plt.barh(range(len(indices)), importance[indices], align='center')
    # If feature names aren't mapped, use generic indices
    if feature_names is not None and len(feature_names) > max(indices):
        plt.yticks(range(len(indices)), [feature_names[i] for i in indices])
    else:
        plt.yticks(range(len(indices)), [f"Feature {i}" for i in indices])
    plt.xlabel('Relative Importance')
    plt.tight_layout()
    plt.savefig('feature_importance.png')
    print("Saved feature_importance.png")
    plt.close()

def plot_autoencoder_loss(autoencoder, X_test, y_test):
    """Plots the reconstruction error distribution for normal vs anomalous traffic."""
    reconstructions = autoencoder.predict(X_test, verbose=0)
    mse = np.mean(np.power(X_test - reconstructions, 2), axis=1)
    
    normal_error = mse[y_test == 0]
    anomaly_error = mse[y_test == 1]
    
    plt.figure(figsize=(8, 5))
    plt.hist(normal_error, bins=50, alpha=0.6, color='blue', label='Normal Traffic')
    plt.hist(anomaly_error, bins=50, alpha=0.6, color='red', label='Anomalous Traffic')
    plt.title('Autoencoder Reconstruction Error Distribution')
    plt.xlabel('Mean Squared Error (MSE)')
    plt.ylabel('Number of Flows')
    plt.legend()
    plt.tight_layout()
    plt.savefig('reconstruction_error.png')
    print("Saved reconstruction_error.png")
    plt.close()