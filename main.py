import numpy as np
import os
from src.data_prep import load_real_flow_data, preprocess_data
from src.models.pipeline import DetectionPipeline
from src.rag_agent.generator import ThreatReportGenerator
from src.evaluate import plot_confusion_matrix, plot_feature_importance, plot_autoencoder_loss

def main():
    print("1. Loading Real Network Flow Data (CIC-IDS-2017)...")
    # Using a 20,000 row sample to ensure fast execution on your machine
    df = load_real_flow_data('data/dataset.csv', sample_size=20000)
    
    print("2. Preprocessing & Scaling Dataset...")
    X_train, X_test, y_train, y_test, scaler = preprocess_data(df)
    
    print("\n3. Initializing & Training ML/DL Pipeline...")
    pipeline = DetectionPipeline(input_dim=X_train.shape[1])
    pipeline.train_all(X_train, y_train)
    
    print("\n4. --- Generating Evaluation Graphs ---")
    # Get predictions for the test set to plot metrics
    print("Evaluating models on test data...")
    y_pred_xgb = pipeline.xgb_model.predict_proba(X_test)[:, 1]
    
    # Generate and save the three visual charts
    plot_confusion_matrix(y_test, y_pred_xgb, threshold=0.8)
    plot_feature_importance(pipeline.xgb_model, feature_names=df.columns)
    plot_autoencoder_loss(pipeline.autoencoder, X_test, y_test)
    print("✅ Graphs saved successfully to your project folder!")
    print("------------------------------------\n")
    
    print("5. Simulating Live Traffic Monitoring...")
    # Isolate an attack row from the evaluation data to test detection capabilities
    attack_indices = np.where(y_test == 1)[0]
    if len(attack_indices) > 0:
        suspicious_flow = X_test[attack_indices[0]].reshape(1, -1)
    else:
        print("No attack samples found in test split. Using fallback sample.")
        suspicious_flow = X_test[0].reshape(1, -1)
    
    # Run through detection pipeline
    ml_metrics = pipeline.analyze_flow(suspicious_flow)
    
    if ml_metrics['is_anomalous']:
        print("\n[!] ANOMALY DETECTED BY PIPELINE.")
        print("Telemetry Data:", ml_metrics)
        
        print("\n6. Triggering Local RAG Threat Agent for Analysis...\n")
        rag_agent = ThreatReportGenerator()
        report = rag_agent.generate_report(ml_metrics, suspicious_flow)
        
        print(report)
    else:
        print("\nTraffic analysis completed. Current flow matches benign baseline metrics.")

if __name__ == "__main__":
    main()