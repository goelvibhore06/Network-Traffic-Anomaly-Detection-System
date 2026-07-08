# 🛡️ Network Traffic Anomaly Detection System

An end-to-end Machine Learning and Deep Learning pipeline designed to classify VPN/tunneled traffic and detect network anomalies from flow-level features. It is augmented with a Retrieval-Augmented Generation (RAG) layer that synthesizes detected anomalies with real-time threat intelligence to generate human-readable security reports.

## 🚀 Key Features
* **Hybrid ML/DL Pipeline:** Utilizes **XGBoost** for high-accuracy supervised classification of tunneled vs. non-tunneled traffic, **LSTMs** to capture temporal flow patterns, and **Autoencoders** for zero-day anomaly detection.
* **Flow-Level Analysis:** Processes standard network flow features (e.g., packet size, inter-arrival time, flow duration) without relying on Deep Packet Inspection (DPI), ensuring privacy and functionality even on encrypted payloads.
* **GenAI Threat Analyst (RAG):** Automatically cross-references anomalous traffic signatures with a vector database of protocols and CVE/threat-intel documents to generate actionable, natural language incident reports.

## 🛠️ Technology Stack
* **Machine Learning:** Scikit-Learn, XGBoost
* **Deep Learning:** PyTorch / TensorFlow (LSTM, Autoencoders)
* **GenAI & RAG:** LangChain, HuggingFace/OpenAI APIs, ChromaDB (Vector Database)
* **Data Processing:** Pandas, NumPy, Scapy (for PCAP to flow conversion)

## 📊 Architecture Flow
1. **Ingestion & Preprocessing:** PCAP files are converted to statistical flow features.
2. **Detection Layer:**
   - *XGBoost:* Classifies known VPN/Tor/Proxy traffic.
   - *Autoencoder:* Flags statistically significant deviations from normal baseline traffic.
   - *LSTM:* Analyzes time-series packet flows for behavioral anomalies.
3. **Context Retrieval (RAG):** If an anomaly is detected, its features are used to query a vector store of threat intelligence.
4. **Report Generation:** An LLM synthesizes the ML outputs and the retrieved context into a SOC-ready incident report.

## 💡 Sample RAG Output
> **[ALERT] High-Confidence Anomaly Detected**
> **Traffic Type:** Likely Encrypted Tunnel (Confidence: 94% - XGBoost)
> **Behavioral Flag:** Sustained high-frequency micro-bursts (LSTM)
> **Threat Context:** The traffic pattern closely matches recent TTPs associated with covert DNS tunneling tools (e.g., Iodine). The inter-arrival times deviate significantly from standard baseline web traffic (Autoencoder Reconstruction Error: 0.82). 
> **Recommendation:** Isolate source IP `192.168.1.45` and investigate process bindings on port 53.

## Model Evaluation & Performance

To evaluate the efficiency of our hybrid detection pipeline, we monitored classification accuracy, network feature weights, and deep-learning reconstruction boundaries.

### 1. Classification Metrics
The Confusion Matrix highlights the pipeline's precision and recall capabilities when evaluating live network traffic streams.

![Confusion Matrix](confusion_matrix.png)

### 2. Feature Importance
Using XGBoost, we mapped which network flow features are the most critical for identifying malicious patterns in the CIC-IDS-2017 dataset.

![Feature Importance](feature_importance.png)

### 3. Deep Learning Reconstruction Error
The Autoencoder establishes a baseline for normal traffic. When anomalous sequence traffic passes through, the Mean Squared Error (MSE) spikes significantly, as visualized below:

![Autoencoder Reconstruction Error](reconstruction_error.png)