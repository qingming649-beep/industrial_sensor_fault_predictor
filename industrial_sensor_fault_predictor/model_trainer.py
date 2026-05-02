import numpy as np
import pandas as pd
import os
import json
from datetime import datetime
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)
from sklearn.model_selection import cross_val_score


class ModelTrainer:
    def __init__(self, model_type='random_forest', random_state=42):
        self.model_type = model_type
        self.random_state = random_state
        self.model = self._create_model()
        self.trained = False
        self.metrics = {}
        
    def _create_model(self):
        if self.model_type == 'random_forest':
            return RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                min_samples_split=5,
                min_samples_leaf=2,
                class_weight='balanced',
                random_state=self.random_state
            )
        elif self.model_type == 'logistic_regression':
            return LogisticRegression(
                max_iter=1000,
                class_weight='balanced',
                random_state=self.random_state
            )
        elif self.model_type == 'svm':
            return SVC(
                kernel='rbf',
                probability=True,
                class_weight='balanced',
                random_state=self.random_state
            )
        else:
            raise ValueError(f"不支持的模型类型: {self.model_type}")
    
    def train(self, X_train, y_train):
        print(f"\n开始训练模型: {self.model_type}")
        print(f"训练数据形状: {X_train.shape}")
        
        self.model.fit(X_train, y_train)
        self.trained = True
        
        print("模型训练完成!")
        
        cv_scores = cross_val_score(self.model, X_train, y_train, cv=5, scoring='roc_auc')
        print(f"交叉验证 ROC-AUC: {cv_scores.mean():.4f} (±{cv_scores.std():.4f})")
        
        return self.model
    
    def evaluate(self, X_test, y_test, feature_names=None, save_dir='results'):
        if not self.trained:
            raise ValueError("模型未训练，请先调用train方法")
        
        print(f"\n{'='*60}")
        print("模型评估结果")
        print(f"{'='*60}")
        
        y_pred = self.model.predict(X_test)
        y_pred_proba = self.model.predict_proba(X_test)[:, 1]
        
        self.metrics = {
            'accuracy': float(accuracy_score(y_test, y_pred)),
            'precision': float(precision_score(y_test, y_pred, zero_division=0)),
            'recall': float(recall_score(y_test, y_pred, zero_division=0)),
            'f1': float(f1_score(y_test, y_pred, zero_division=0)),
            'roc_auc': float(roc_auc_score(y_test, y_pred_proba)),
            'evaluation_time': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        }
        
        print(f"\n分类指标:")
        print(f"  准确率 (Accuracy):      {self.metrics['accuracy']:.4f}")
        print(f"  精确率 (Precision):     {self.metrics['precision']:.4f}")
        print(f"  召回率 (Recall):        {self.metrics['recall']:.4f}")
        print(f"  F1分数 (F1-Score):      {self.metrics['f1']:.4f}")
        print(f"  ROC-AUC:                 {self.metrics['roc_auc']:.4f}")
        
        cm = confusion_matrix(y_test, y_pred)
        print(f"\n混淆矩阵:")
        print(f"  真负例 (TN): {cm[0][0]}  假正例 (FP): {cm[0][1]}")
        print(f"  假负例 (FN): {cm[1][0]}  真正例 (TP): {cm[1][1]}")
        
        class_report = classification_report(y_test, y_pred, target_names=['正常', '故障'])
        print(f"\n分类报告:")
        print(class_report)
        
        feature_importance_data = None
        if feature_names is not None and hasattr(self.model, 'feature_importances_'):
            print(f"\n{'='*60}")
            print("特征重要性分析 (Top 20)")
            print(f"{'='*60}")
            
            importances = self.model.feature_importances_
            indices = np.argsort(importances)[::-1]
            
            print(f"\n{'排名':<6} {'特征名':<40} {'重要性':<10}")
            print("-" * 60)
            for i, idx in enumerate(indices[:20]):
                print(f"{i+1:<6} {feature_names[idx]:<40} {importances[idx]:.4f}")
            
            feature_importance_data = {
                'feature_names': [feature_names[idx] for idx in indices],
                'importances': [float(importances[idx]) for idx in indices]
            }
        
        if save_dir:
            self._save_evaluation_results(save_dir, cm, class_report, feature_importance_data, y_test, y_pred, y_pred_proba)
        
        return self.metrics
    
    def _save_evaluation_results(self, save_dir, cm, class_report, feature_importance_data, y_true, y_pred, y_pred_proba):
        try:
            os.makedirs(save_dir, exist_ok=True)
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            
            metrics_file = os.path.join(save_dir, f'evaluation_metrics_{timestamp}.json')
            with open(metrics_file, 'w', encoding='utf-8') as f:
                json.dump(self.metrics, f, ensure_ascii=False, indent=2)
            print(f"\n评估指标已保存: {metrics_file}")
            
            cm_file = os.path.join(save_dir, f'confusion_matrix_{timestamp}.csv')
            cm_df = pd.DataFrame(
                cm,
                index=['实际正常', '实际故障'],
                columns=['预测正常', '预测故障']
            )
            cm_df.to_csv(cm_file, encoding='utf-8-sig')
            print(f"混淆矩阵已保存: {cm_file}")
            
            report_file = os.path.join(save_dir, f'classification_report_{timestamp}.txt')
            with open(report_file, 'w', encoding='utf-8') as f:
                f.write("=" * 60 + "\n")
                f.write("分类报告\n")
                f.write("=" * 60 + "\n\n")
                f.write(class_report)
                f.write("\n\n" + "=" * 60 + "\n")
                f.write("混淆矩阵\n")
                f.write("=" * 60 + "\n\n")
                f.write(f"真负例 (TN): {cm[0][0]}  假正例 (FP): {cm[0][1]}\n")
                f.write(f"假负例 (FN): {cm[1][0]}  真正例 (TP): {cm[1][1]}\n")
                f.write(f"\n详细指标:\n")
                f.write(f"  准确率 (Accuracy):  {self.metrics['accuracy']:.4f}\n")
                f.write(f"  精确率 (Precision): {self.metrics['precision']:.4f}\n")
                f.write(f"  召回率 (Recall):    {self.metrics['recall']:.4f}\n")
                f.write(f"  F1分数 (F1-Score):  {self.metrics['f1']:.4f}\n")
                f.write(f"  ROC-AUC:             {self.metrics['roc_auc']:.4f}\n")
            print(f"分类报告已保存: {report_file}")
            
            if feature_importance_data:
                fi_file = os.path.join(save_dir, f'feature_importance_{timestamp}.csv')
                fi_df = pd.DataFrame({
                    'feature_name': feature_importance_data['feature_names'],
                    'importance': feature_importance_data['importances'],
                    'rank': range(1, len(feature_importance_data['feature_names']) + 1)
                })
                fi_df.to_csv(fi_file, index=False, encoding='utf-8-sig')
                print(f"特征重要性已保存: {fi_file}")
            
            predictions_file = os.path.join(save_dir, f'predictions_{timestamp}.csv')
            pred_df = pd.DataFrame({
                'y_true': y_true,
                'y_pred': y_pred,
                'y_prob': y_pred_proba
            })
            pred_df.to_csv(predictions_file, index=False)
            print(f"预测结果已保存: {predictions_file}")
            
            latest_metrics = os.path.join(save_dir, 'latest_metrics.json')
            with open(latest_metrics, 'w', encoding='utf-8') as f:
                json.dump(self.metrics, f, ensure_ascii=False, indent=2)
            print(f"最新指标已保存: {latest_metrics}")
            
        except Exception as e:
            print(f"保存评估结果时出错: {e}")
    
    def predict(self, X):
        if not self.trained:
            raise ValueError("模型未训练，请先调用train方法")
        return self.model.predict(X)
    
    def predict_proba(self, X):
        if not self.trained:
            raise ValueError("模型未训练，请先调用train方法")
        return self.model.predict_proba(X)
    
    def save_model(self, filepath):
        joblib.dump({
            'model': self.model,
            'model_type': self.model_type,
            'random_state': self.random_state,
            'trained': self.trained,
            'metrics': self.metrics
        }, filepath)
        print(f"\n模型已保存到: {filepath}")
    
    def load_model(self, filepath):
        data = joblib.load(filepath)
        self.model = data['model']
        self.model_type = data['model_type']
        self.random_state = data['random_state']
        self.trained = data['trained']
        self.metrics = data.get('metrics', {})
        print(f"模型已从: {filepath} 加载")
        if self.metrics:
            print(f"加载的模型指标: ROC-AUC = {self.metrics.get('roc_auc', 'N/A')}")


if __name__ == "__main__":
    from data_generator import SensorDataGenerator
    from feature_engineer import FeatureEngineer
    
    generator = SensorDataGenerator(random_seed=42)
    df = generator.generate_dataset(n_samples=5000, fault_ratio=0.2)
    
    engineer = FeatureEngineer()
    features = engineer.build_features(df, window_size=5)
    
    X_train, X_test, y_train, y_test, cols = engineer.prepare_training_data(features)
    
    trainer = ModelTrainer(model_type='random_forest', random_state=42)
    trainer.train(X_train, y_train)
    trainer.evaluate(X_test, y_test, feature_names=cols)
    
    trainer.save_model('models/fault_predictor.pkl')
    engineer.save_scaler('models/scaler.pkl')
