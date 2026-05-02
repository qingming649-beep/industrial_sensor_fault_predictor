import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import joblib


class FeatureEngineer:
    def __init__(self):
        self.scaler = StandardScaler()
        self.feature_columns = None
        self.fitted = False
        
    def load_data(self, filepath):
        df = pd.read_csv(filepath, parse_dates=['timestamp'])
        return df
    
    def extract_basic_features(self, df):
        features = df.copy()
        
        features['vibration_total'] = np.sqrt(
            features['vibration_x']**2 + 
            features['vibration_y']**2 + 
            features['vibration_z']**2
        )
        
        features['power'] = features['current'] * features['voltage']
        
        features['current_ratio'] = features['current'] / 10.0
        features['voltage_ratio'] = features['voltage'] / 220.0
        
        return features
    
    def extract_statistical_features(self, df, window_size=5):
        features = df.copy()
        
        sensor_cols = ['temperature', 'humidity', 'vibration_x', 'vibration_y', 
                       'vibration_z', 'current', 'voltage', 'vibration_total', 'power']
        
        for col in sensor_cols:
            if col in features.columns:
                features[f'{col}_rolling_mean_{window_size}'] = features[col].rolling(
                    window=window_size, min_periods=1).mean()
                features[f'{col}_rolling_std_{window_size}'] = features[col].rolling(
                    window=window_size, min_periods=1).std()
                features[f'{col}_rolling_max_{window_size}'] = features[col].rolling(
                    window=window_size, min_periods=1).max()
                features[f'{col}_rolling_min_{window_size}'] = features[col].rolling(
                    window=window_size, min_periods=1).min()
                
                features[f'{col}_diff'] = features[col].diff()
                features[f'{col}_pct_change'] = features[col].pct_change()
        
        features = features.fillna(0)
        features = features.replace([np.inf, -np.inf], 0)
        
        return features
    
    def extract_threshold_features(self, df):
        features = df.copy()
        
        features['temp_over_threshold'] = (features['temperature'] > 38.0).astype(int)
        features['vibration_over_threshold'] = (features['vibration_total'] > 1.5).astype(int)
        features['current_anomaly_low'] = (features['current'] < 7.0).astype(int)
        features['current_anomaly_high'] = (features['current'] > 13.0).astype(int)
        features['voltage_anomaly_low'] = (features['voltage'] < 210.0).astype(int)
        features['voltage_anomaly_high'] = (features['voltage'] > 230.0).astype(int)
        features['humidity_low'] = (features['humidity'] < 30.0).astype(int)
        
        features['anomaly_score'] = (
            features['temp_over_threshold'] +
            features['vibration_over_threshold'] +
            features['current_anomaly_low'] +
            features['current_anomaly_high'] +
            features['voltage_anomaly_low'] +
            features['voltage_anomaly_high'] +
            features['humidity_low']
        )
        
        return features
    
    def build_features(self, df, window_size=5):
        print(f"开始特征工程...")
        print(f"原始特征数: {len(df.columns)}")
        
        features = self.extract_basic_features(df)
        features = self.extract_statistical_features(features, window_size)
        features = self.extract_threshold_features(features)
        
        print(f"特征工程完成，总特征数: {len(features.columns)}")
        
        return features
    
    def prepare_training_data(self, df, test_size=0.2, random_state=42):
        exclude_cols = ['timestamp', 'fault', 'fault_type']
        feature_cols = [col for col in df.columns if col not in exclude_cols]
        
        X = df[feature_cols].values
        y = df['fault'].values
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        self.feature_columns = feature_cols
        self.fitted = True
        
        print(f"训练集大小: {X_train_scaled.shape}")
        print(f"测试集大小: {X_test_scaled.shape}")
        print(f"训练集故障比例: {np.mean(y_train):.2%}")
        print(f"测试集故障比例: {np.mean(y_test):.2%}")
        
        return X_train_scaled, X_test_scaled, y_train, y_test, feature_cols
    
    def transform_new_data(self, df):
        if not self.fitted:
            raise ValueError("Scaler未拟合，请先调用prepare_training_data")
        
        exclude_cols = ['timestamp', 'fault', 'fault_type']
        feature_cols = [col for col in self.feature_columns if col in df.columns]
        
        X = df[feature_cols].values
        X_scaled = self.scaler.transform(X)
        
        return X_scaled
    
    def save_scaler(self, filepath):
        joblib.dump({'scaler': self.scaler, 'feature_columns': self.feature_columns}, filepath)
        print(f"Scaler已保存到: {filepath}")
    
    def load_scaler(self, filepath):
        data = joblib.load(filepath)
        self.scaler = data['scaler']
        self.feature_columns = data['feature_columns']
        self.fitted = True
        print(f"Scaler已从: {filepath} 加载")


if __name__ == "__main__":
    from data_generator import SensorDataGenerator
    
    generator = SensorDataGenerator(random_seed=42)
    df = generator.generate_dataset(n_samples=2000, fault_ratio=0.2)
    
    engineer = FeatureEngineer()
    features = engineer.build_features(df, window_size=5)
    
    X_train, X_test, y_train, y_test, cols = engineer.prepare_training_data(features)
    
    engineer.save_scaler('models/scaler.pkl')
