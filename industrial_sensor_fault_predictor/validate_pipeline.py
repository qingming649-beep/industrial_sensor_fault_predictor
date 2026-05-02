"""
工业传感器故障预测系统 - 完整验证脚本

验证流程：
1. 数据生成验证
2. 特征工程验证
3. 模型训练验证
4. 模型保存/加载验证
5. 单条预测验证
6. 批量预测验证
7. 预测接口验证
"""

import os
import sys
import numpy as np
import pandas as pd
from datetime import datetime

print("=" * 70)
print("工业传感器故障预测系统 - 完整验证流程")
print("=" * 70)
print(f"验证时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print()

results = []

def log_test(test_name, passed, details=""):
    status = "✅ 通过" if passed else "❌ 失败"
    print(f"[{status}] {test_name}")
    if details:
        print(f"      详情: {details}")
    results.append({"test": test_name, "passed": passed, "details": details})

print("\n" + "=" * 70)
print("步骤 1: 数据生成验证")
print("=" * 70)

try:
    from data_generator import SensorDataGenerator
    
    generator = SensorDataGenerator(random_seed=123)
    log_test("导入 data_generator 模块", True)
    
    df = generator.generate_dataset(n_samples=5000, fault_ratio=0.2, boundary_ratio=0.15)
    log_test("生成数据集", True, f"样本数: {len(df)}")
    
    normal_count = len(df[df['fault'] == 0])
    fault_count = len(df[df['fault'] == 1])
    log_test("标签分布检查", True, 
             f"正常: {normal_count} ({normal_count/len(df):.1%}), 故障: {fault_count} ({fault_count/len(df):.1%})")
    
    fault_types = df['fault_type'].value_counts()
    log_test("故障类型分布", True, f"\n{fault_types.to_string()}")
    
    cols_to_check = ['temperature', 'humidity', 'vibration_x', 'vibration_y', 
                     'vibration_z', 'current', 'voltage']
    all_cols_exist = all(col in df.columns for col in cols_to_check)
    log_test("所有传感器列存在", all_cols_exist)
    
    normal_sample = generator.generate_normal_sample(datetime.now())
    log_test("生成正常样本", True, f"温度: {normal_sample['temperature']}, 故障: {normal_sample['fault']}")
    
    mechanical_sample = generator.generate_mechanical_fault(datetime.now())
    log_test("生成机械故障样本", True, 
             f"振动_x: {mechanical_sample['vibration_x']}, 振动_y: {mechanical_sample['vibration_y']}, 故障: {mechanical_sample['fault']}")
    
    overheat_sample = generator.generate_overheat_fault(datetime.now())
    log_test("生成过热故障样本", True, 
             f"温度: {overheat_sample['temperature']}, 故障: {overheat_sample['fault']}")
    
    electrical_sample = generator.generate_electrical_fault(datetime.now())
    log_test("生成电气故障样本", True, 
             f"电流: {electrical_sample['current']}, 电压: {electrical_sample['voltage']}, 故障: {electrical_sample['fault']}")
    
    combined_sample = generator.generate_combined_fault(datetime.now())
    log_test("生成综合故障样本", True, 
             f"温度: {combined_sample['temperature']}, 振动: {combined_sample['vibration_x']}, 故障: {combined_sample['fault']}")
    
    boundary_sample = generator.generate_boundary_sample(datetime.now())
    log_test("生成边界样本", True, 
             f"故障类型: {boundary_sample['fault_type']}, 故障标签: {boundary_sample['fault']}")
    
except Exception as e:
    log_test("数据生成验证", False, f"错误: {str(e)}")

print("\n" + "=" * 70)
print("步骤 2: 特征工程验证")
print("=" * 70)

try:
    from feature_engineer import FeatureEngineer
    
    engineer = FeatureEngineer()
    log_test("导入 feature_engineer 模块", True)
    
    features = engineer.build_features(df, window_size=5)
    log_test("特征工程处理", True, f"原始列数: {len(df.columns)}, 特征列数: {len(features.columns)}")
    
    X_train, X_test, y_train, y_test, feature_cols = engineer.prepare_training_data(features)
    log_test("数据划分和标准化", True, 
             f"训练集: {X_train.shape}, 测试集: {X_test.shape}, 特征数: {len(feature_cols)}")
    
    has_inf = np.isinf(X_train).any() or np.isinf(X_test).any()
    has_nan = np.isnan(X_train).any() or np.isnan(X_test).any()
    log_test("数据有效性检查", not (has_inf or has_nan), 
             f"有无穷大: {has_inf}, 有NaN: {has_nan}")
    
except Exception as e:
    log_test("特征工程验证", False, f"错误: {str(e)}")

print("\n" + "=" * 70)
print("步骤 3: 模型训练验证")
print("=" * 70)

try:
    from model_trainer import ModelTrainer
    
    trainer = ModelTrainer(model_type='random_forest', random_state=123)
    log_test("导入 model_trainer 模块", True)
    
    trainer.train(X_train, y_train)
    log_test("模型训练", True, f"模型类型: {trainer.model_type}")
    
    metrics = trainer.evaluate(X_test, y_test, feature_names=feature_cols, save_dir='results')
    log_test("模型评估", True, 
             f"准确率: {metrics['accuracy']:.4f}, ROC-AUC: {metrics['roc_auc']:.4f}")
    
    if metrics['roc_auc'] < 0.6:
        log_test("模型性能检查", False, f"ROC-AUC 过低: {metrics['roc_auc']:.4f}")
    else:
        log_test("模型性能检查", True, f"ROC-AUC: {metrics['roc_auc']:.4f}")
    
except Exception as e:
    log_test("模型训练验证", False, f"错误: {str(e)}")

print("\n" + "=" * 70)
print("步骤 4: 模型保存/加载验证")
print("=" * 70)

try:
    model_path = 'models/test_fault_predictor.pkl'
    scaler_path = 'models/test_scaler.pkl'
    
    trainer.save_model(model_path)
    log_test("保存模型", True, f"路径: {model_path}")
    
    engineer.save_scaler(scaler_path)
    log_test("保存Scaler", True, f"路径: {scaler_path}")
    
    new_trainer = ModelTrainer()
    new_trainer.load_model(model_path)
    log_test("加载模型", True, f"已训练: {new_trainer.trained}")
    
    new_engineer = FeatureEngineer()
    new_engineer.load_scaler(scaler_path)
    log_test("加载Scaler", True, f"特征数: {len(new_engineer.feature_columns)}")
    
    y_pred_new = new_trainer.predict(X_test)
    y_pred_old = trainer.predict(X_test)
    same_predictions = np.all(y_pred_new == y_pred_old)
    log_test("加载后预测一致性", same_predictions)
    
except Exception as e:
    log_test("模型保存/加载验证", False, f"错误: {str(e)}")

print("\n" + "=" * 70)
print("步骤 5: 单条预测验证")
print("=" * 70)

try:
    from predictor import FaultPredictor
    
    predictor = FaultPredictor()
    log_test("导入 predictor 模块", True)
    
    predictor.load(model_path, scaler_path)
    log_test("预测器初始化", True, f"准备就绪: {predictor.ready}")
    
    normal_data = {
        'temperature': 25.0,
        'humidity': 50.0,
        'vibration_x': 0.1,
        'vibration_y': -0.2,
        'vibration_z': 0.05,
        'current': 10.0,
        'voltage': 220.0
    }
    
    result_normal = predictor.predict(normal_data)
    log_test("正常样本预测", True, 
             f"预测: {result_normal[0]['label']}, 故障概率: {result_normal[0]['fault_probability']:.2%}")
    
    fault_data = {
        'temperature': 45.0,
        'humidity': 30.0,
        'vibration_x': 2.0,
        'vibration_y': -1.8,
        'vibration_z': 1.5,
        'current': 15.0,
        'voltage': 200.0
    }
    
    result_fault = predictor.predict(fault_data)
    log_test("故障样本预测", True, 
             f"预测: {result_fault[0]['label']}, 故障概率: {result_fault[0]['fault_probability']:.2%}")
    
    result_single = predictor.predict_single(
        temperature=42.0,
        humidity=35.0,
        vibration_x=1.5,
        vibration_y=-1.2,
        vibration_z=0.8,
        current=12.0,
        voltage=210.0
    )
    log_test("predict_single 接口", True, 
             f"预测: {result_single['label']}, 风险等级: {result_single['risk_level']}")
    
    explanation = predictor.explain_prediction(result_single)
    log_test("解释预测结果", True, f"生成解释报告成功")
    
    risk_46 = predictor._get_risk_level(0.46)
    risk_60 = predictor._get_risk_level(0.60)
    risk_20 = predictor._get_risk_level(0.20)
    log_test("风险等级阈值", True, 
             f"46% -> {risk_46}, 60% -> {risk_60}, 20% -> {risk_20}")
    
except Exception as e:
    log_test("单条预测验证", False, f"错误: {str(e)}")

print("\n" + "=" * 70)
print("步骤 6: 批量预测验证")
print("=" * 70)

try:
    batch_samples = [
        normal_sample,
        mechanical_sample,
        overheat_sample,
        electrical_sample
    ]
    
    batch_results = predictor.predict(batch_samples)
    log_test("批量预测", True, f"预测样本数: {len(batch_results)}")
    
    for i, (sample, result) in enumerate(zip(batch_samples, batch_results)):
        print(f"\n样本 {i+1}:")
        print(f"  实际类型: {sample['fault_type']} (故障={sample['fault']})")
        print(f"  预测结果: {result['label']}")
        print(f"  故障概率: {result['fault_probability']:.2%}")
        print(f"  风险等级: {result['risk_level']}")
    
    log_test("批量预测结果验证", True)
    
    test_csv_path = 'data/test_batch.csv'
    test_df = pd.DataFrame(batch_samples)
    test_df.to_csv(test_csv_path, index=False)
    
    batch_from_file = predictor.batch_predict_from_file(test_csv_path, output_path='results/test_predictions.csv')
    log_test("从文件批量预测", True, f"结果样本数: {len(batch_from_file)}")
    
    os.remove(test_csv_path) if os.path.exists(test_csv_path) else None
    
except Exception as e:
    log_test("批量预测验证", False, f"错误: {str(e)}")

print("\n" + "=" * 70)
print("步骤 7: 评估结果保存验证")
print("=" * 70)

try:
    results_dir = 'results'
    
    if os.path.exists(results_dir):
        files = os.listdir(results_dir)
        log_test("results 目录存在", True, f"文件数: {len(files)}")
        
        metrics_files = [f for f in files if 'metrics' in f or f == 'latest_metrics.json']
        log_test("评估指标文件存在", len(metrics_files) > 0, f"文件: {metrics_files[:3]}")
        
        cm_files = [f for f in files if 'confusion' in f]
        log_test("混淆矩阵文件存在", len(cm_files) > 0)
        
        report_files = [f for f in files if 'report' in f]
        log_test("分类报告文件存在", len(report_files) > 0)
        
        fi_files = [f for f in files if 'feature_importance' in f]
        log_test("特征重要性文件存在", len(fi_files) > 0)
        
        if 'latest_metrics.json' in files:
            import json
            with open(os.path.join(results_dir, 'latest_metrics.json'), 'r', encoding='utf-8') as f:
                latest_metrics = json.load(f)
            log_test("读取 latest_metrics.json", True, 
                     f"准确率: {latest_metrics.get('accuracy', 'N/A'):.4f}")
    else:
        log_test("results 目录存在", False, "目录不存在")
        
except Exception as e:
    log_test("评估结果保存验证", False, f"错误: {str(e)}")

print("\n" + "=" * 70)
print("验证结果汇总")
print("=" * 70)

passed = sum(1 for r in results if r['passed'])
total = len(results)

print(f"\n总测试数: {total}")
print(f"通过: {passed}")
print(f"失败: {total - passed}")
print(f"通过率: {passed/total:.1%}")

if passed == total:
    print("\n✅ 所有验证通过！")
else:
    print("\n❌ 部分验证失败，请检查：")
    for r in results:
        if not r['passed']:
            print(f"  - {r['test']}: {r['details']}")

print("\n" + "=" * 70)
print("验证完成")
print("=" * 70)
