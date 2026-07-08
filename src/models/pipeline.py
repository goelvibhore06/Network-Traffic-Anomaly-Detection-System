import numpy as np
import xgboost as xgb
from keras.models import Sequential, Model
from keras.layers import Input, Dense, LSTM

class DetectionPipeline:
    def __init__(self, input_dim):
        self.input_dim = input_dim
        self.xgb_model = xgb.XGBClassifier(use_label_encoder=False, eval_metric='logloss')
        self.autoencoder = self._build_autoencoder()
        self.lstm = self._build_lstm()

    def _build_autoencoder(self):
        input_layer = Input(shape=(self.input_dim,))
        encoded = Dense(32, activation='relu')(input_layer)
        encoded = Dense(16, activation='relu')(encoded)
        decoded = Dense(32, activation='relu')(encoded)
        decoded = Dense(self.input_dim, activation='linear')(decoded)
        
        autoencoder = Model(inputs=input_layer, outputs=decoded)
        autoencoder.compile(optimizer='adam', loss='mse')
        return autoencoder

    def _build_lstm(self):
        model = Sequential([
            LSTM(32, activation='relu', input_shape=(1, self.input_dim)),
            Dense(1, activation='sigmoid')
        ])
        model.compile(optimizer='adam', loss='binary_crossentropy')
        return model

    def train_all(self, X_train, y_train):
        print("Training XGBoost (Supervised Classification)...")
        self.xgb_model.fit(X_train, y_train)
        
        print("Training Autoencoder (Unsupervised on Normal traffic only)...")
        X_normal = X_train[y_train == 0]
        self.autoencoder.fit(X_normal, X_normal, epochs=5, batch_size=64, verbose=1)
        
        print("Training LSTM (Sequence Modeling)...")
        X_lstm = X_train.reshape((X_train.shape[0], 1, X_train.shape[1]))
        self.lstm.fit(X_lstm, y_train, epochs=3, batch_size=64, verbose=1)

    def analyze_flow(self, flow_features):
        """Analyzes a single flow and returns anomaly scores."""
        xgb_prob = self.xgb_model.predict_proba(flow_features)[0][1]
        
        reconstruction = self.autoencoder.predict(flow_features, verbose=0)
        mse = np.mean(np.power(flow_features - reconstruction, 2), axis=1)[0]
        
        lstm_input = flow_features.reshape((1, 1, self.input_dim))
        lstm_prob = self.lstm.predict(lstm_input, verbose=0)[0][0]
        
        # Thresholds can be adjusted based on evaluation
        is_anomalous = (xgb_prob > 0.8) or (mse > 3.0) or (lstm_prob > 0.8)
        
        return {
            "is_anomalous": bool(is_anomalous),
            "xgb_vpn_confidence": round(float(xgb_prob), 2),
            "autoencoder_mse": round(float(mse), 2),
            "lstm_sequence_risk": round(float(lstm_prob), 2)
        }