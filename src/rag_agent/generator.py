import numpy as np

class ThreatReportGenerator:
    def __init__(self, api_key=None):
        # No API key needed anymore for local execution
        self.knowledge_base = self._initialize_knowledge_base()
        
    def _initialize_knowledge_base(self):
        """A localized vector-style knowledge base containing threat intelligence."""
        return [
            {
                "keywords": ["xgb_vpn_confidence", "autoencoder_mse"],
                "text": "High reconstruction error combined with anomalous flow metrics strongly indicates covert tunneling protocols (e.g., Iodine or Tor) attempting to evade perimeter firewalls via non-standard ports."
            },
            {
                "keywords": ["lstm_sequence_risk"],
                "text": "Repetitive, high-frequency micro-burst patterns flagged by sequence modeling are highly characteristic of automated Command and Control (C2) beaconing behavior often seen in active botnet traffic."
            },
            {
                "keywords": ["default"],
                "text": "The observed flow features deviate significantly from established baseline behavioral profiles, representing an unclassified anomaly or potential zero-day payload signature."
            }
        ]

    def _retrieve_context(self, ml_metrics):
        """Simulates a vector database similarity search by matching telemetry flags."""
        retrieved_segments = []
        
        if ml_metrics.get("xgb_vpn_confidence", 0) > 0.7 or ml_metrics.get("autoencoder_mse", 0) > 2.0:
            retrieved_segments.append(self.knowledge_base[0]["text"])
            
        if ml_metrics.get("lstm_sequence_risk", 0) > 0.7:
            retrieved_segments.append(self.knowledge_base[1]["text"])
            
        if not retrieved_segments:
            retrieved_segments.append(self.knowledge_base[2]["text"])
            
        return " ".join(retrieved_segments)

    def generate_report(self, ml_metrics, raw_features=None):
        """Synthesizes ML telemetry metrics with retrieved threat context into a report."""
        # Step 1: Context Retrieval
        context = self._retrieve_context(ml_metrics)
        
        # Step 2: Contextual Generation (Deterministic Local Synthesis)
        traffic_type = "Suspicious Encrypted Tunnel / Proxy" if ml_metrics["xgb_vpn_confidence"] > 0.5 else "Unknown Network Anomaly"
        
        report = f"""[ALERT] High-Confidence Anomaly Detected
------------------------------------------------------------
• Traffic Type & Confidence: {traffic_type} (XGBoost Conf: {ml_metrics['xgb_vpn_confidence'] * 100:.1f}%)
• Behavioral Flags:
  - Deep Autoencoder Reconstruction Error: {ml_metrics['autoencoder_mse']} (Baseline Deviation)
  - LSTM Sequential Risk Score: {ml_metrics['lstm_sequence_risk'] * 100:.1f}% (Temporal Pattern Match)
  
• Threat Context:
  {context}
  
• Recommended Action:
  1. Immediately isolate the originating host IP asset from the local subnet.
  2. Inspect active process sockets binding to anomalous ports.
  3. Terminate the matching stateful network flow and flag for administrative review.
------------------------------------------------------------"""
        return report