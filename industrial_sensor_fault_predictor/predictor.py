import numpy as np
import pandas as pd
from datetime import datetime
from typing import List, Dict, Union, Optional

from data_generator import SensorDataGenerator
from feature_engineer import FeatureEngineer
from model_trainer import ModelTrainer


class FaultPredictor:
    def __init__(self, model_path: str = None, scaler_path: str = None):
        self.model = None
        self.scaler = None
        self.feature_columns = None
        self.ready = False
        
        if model_path and scaler_path:
            self.load(model_path, scaler_path)
    
    def load(self, model_path: str, scaler_path: str):
        print(f"\n加载模型和Scaler...")
        
        trainer = ModelTrainer()
        trainer.load_model(model_path)
        self.model = trainer
        
        engineer = FeatureEngineer()
        engineer.load_scaler(scaler_path)
        self.scaler = engineer
        self.feature_columns = engineer.feature_columns
        
        self.ready = True
        print(f"预测器准备就绪!")
        return self
    
    def _validate_input(self, data: Union[Dict, pd.DataFrame, List[Dict]]):
        required_fields = ['temperature', 'humidity', 'vibration_x', 'vibration_y', 
                          'vibration_z', 'current', 'voltage']
        
        if isinstance(data, dict):
            for field in required_fields:
                if field not in data:
                    raise ValueError(f"缺少必要字段: {field}")
            return pd.DataFrame([data])
        
        elif isinstance(data, list):
            for i, item in enumerate(data):
                for field in required_fields:
                    if field not in item:
                        raise ValueError(f"第{i}条数据缺少必要字段: {field}")
            return pd.DataFrame(data)
        
        elif isinstance(data, pd.DataFrame):
            for field in required_fields:
                if field not in data.columns:
                    raise ValueError(f"DataFrame缺少必要列: {field}")
            return data.copy()
        
        else:
            raise ValueError(f"不支持的数据类型: {type(data)}")
    
    def predict(self, data: Union[Dict, pd.DataFrame, List[Dict]], 
                return_proba: bool = True) -> List[Dict]:
        if not self.ready:
            raise ValueError("预测器未初始化，请先加载模型")
        
        df = self._validate_input(data)
        
        if 'timestamp' not in df.columns:
            df['timestamp'] = pd.date_range(start=datetime.now(), 
                                            periods=len(df), freq='s')
        
        engineer = FeatureEngineer()
        features = engineer.build_features(df, window_size=5)
        
        X_scaled = self.scaler.transform_new_data(features)
        
        predictions = self.model.predict(X_scaled)
        probabilities = self.model.predict_proba(X_scaled)
        
        results = []
        for i, (pred, proba) in enumerate(zip(predictions, probabilities)):
            result = {
                'prediction': int(pred),
                'label': '故障' if pred == 1 else '正常',
                'confidence': float(max(proba)),
                'fault_probability': float(proba[1]),
                'normal_probability': float(proba[0])
            }
            
            risk_level = self._get_risk_level(proba[1])
            result['risk_level'] = risk_level
            result['recommendation'] = self._get_recommendation(risk_level)
            
            results.append(result)
        
        return results
    
    def predict_single(self, temperature: float, humidity: float, 
                       vibration_x: float, vibration_y: float, vibration_z: float,
                       current: float, voltage: float) -> Dict:
        data = {
            'temperature': temperature,
            'humidity': humidity,
            'vibration_x': vibration_x,
            'vibration_y': vibration_y,
            'vibration_z': vibration_z,
            'current': current,
            'voltage': voltage
        }
        
        results = self.predict(data)
        return results[0]
    
    def _get_risk_level(self, fault_probability: float) -> str:
        if fault_probability >= 0.6:
            return '高风险'
        elif fault_probability >= 0.4:
            return '中风险'
        elif fault_probability >= 0.2:
            return '低风险'
        else:
            return '正常'
    
    def _get_recommendation(self, risk_level: str) -> str:
        recommendations = {
            '高风险': '立即停机检查！设备存在严重故障风险，建议紧急维护。',
            '中风险': '建议安排近期维护。设备存在潜在故障风险，建议密切监控。',
            '低风险': '建议增加监控频率。设备存在轻微异常，需关注后续数据变化。',
            '正常': '设备运行正常。建议继续按常规周期进行维护。'
        }
        return recommendations.get(risk_level, '未知风险等级')
    
    def batch_predict_from_file(self, csv_path: str, 
                                 output_path: str = None) -> pd.DataFrame:
        df = pd.read_csv(csv_path)
        predictions = self.predict(df)
        
        pred_df = pd.DataFrame(predictions)
        
        result_df = pd.concat([df.reset_index(drop=True), pred_df], axis=1)
        
        if output_path:
            result_df.to_csv(output_path, index=False)
            print(f"预测结果已保存到: {output_path}")
        
        return result_df
    
    def explain_prediction(self, prediction_result: Dict) -> str:
        explanation = f"""
{'='*60}
故障风险评估报告
{'='*60}

预测结果:
  - 分类标签: {prediction_result['label']}
  - 故障概率: {prediction_result['fault_probability']:.2%}
  - 置信度: {prediction_result['confidence']:.2%}

风险等级: {prediction_result['risk_level']}

建议: {prediction_result['recommendation']}

{'='*60}
"""
        return explanation


if __name__ == "__main__":
    print("测试预测接口...")
    
    generator = SensorDataGenerator(random_seed=999)
    
    normal_sample = generator.generate_normal_sample(datetime.now())
    print(f"\n正常样本数据:")
    for k, v in normal_sample.items():
        if k not in ['timestamp', 'fault', 'fault_type']:
            print(f"  {k}: {v}")
    
    fault_sample = generator.generate_overheat_fault(datetime.now())
    print(f"\n故障样本数据 (过热):")
    for k, v in fault_sample.items():
        if k not in ['timestamp', 'fault', 'fault_type']:
            print(f"  {k}: {v}")
    
    predictor = FaultPredictor()
    try:
        predictor.load('models/fault_predictor.pkl', 'models/scaler.pkl')
        
        print(f"\n{'='*60}")
        print("测试正常样本预测:")
        result = predictor.predict(normal_sample)
        print(predictor.explain_prediction(result[0]))
        
        print(f"\n{'='*60}")
        print("测试故障样本预测:")
        result = predictor.predict(fault_sample)
        print(predictor.explain_prediction(result[0]))
        
        print(f"\n{'='*60}")
        print("测试批量预测:")
        batch_data = [
            generator.generate_normal_sample(datetime.now()),
            generator.generate_mechanical_fault(datetime.now()),
            generator.generate_electrical_fault(datetime.now()),
        ]
        results = predictor.predict(batch_data)
        for i, r in enumerate(results):
            print(f"\n样本 {i+1}:")
            print(f"  实际类型: {batch_data[i]['fault_type']}")
            print(f"  预测结果: {r['label']} (故障概率: {r['fault_probability']:.2%})")
        
    except FileNotFoundError as e:
        print(f"\n警告: 模型文件未找到，请先运行训练流程。错误: {e}")
