import argparse
import os
from datetime import datetime

from data_generator import SensorDataGenerator
from feature_engineer import FeatureEngineer
from model_trainer import ModelTrainer
from predictor import FaultPredictor


def train_pipeline(n_samples=10000, fault_ratio=0.2, boundary_ratio=0.15, 
                   model_type='random_forest',
                   data_output='data/sensor_data.csv', model_output='models/fault_predictor.pkl',
                   scaler_output='models/scaler.pkl', results_dir='results',
                   random_seed=42):
    print(f"\n{'#'*70}")
    print("# 工业传感器故障预测系统 - 训练流程")
    print(f"{'#'*70}\n")
    
    print(f"[1/5] 生成传感器数据...")
    print(f"  样本总数: {n_samples}")
    print(f"  故障比例: {fault_ratio:.1%}")
    print(f"  边界样本比例: {boundary_ratio:.1%}")
    generator = SensorDataGenerator(random_seed=random_seed)
    df = generator.generate_dataset(n_samples=n_samples, fault_ratio=fault_ratio, 
                                    boundary_ratio=boundary_ratio)
    generator.save_to_csv(df, data_output)
    
    print(f"\n[2/5] 特征工程...")
    engineer = FeatureEngineer()
    features = engineer.build_features(df, window_size=5)
    
    print(f"\n[3/5] 数据预处理和划分...")
    X_train, X_test, y_train, y_test, feature_cols = engineer.prepare_training_data(features)
    
    print(f"\n[4/5] 训练模型 ({model_type})...")
    trainer = ModelTrainer(model_type=model_type, random_state=random_seed)
    trainer.train(X_train, y_train)
    
    print(f"\n[5/5] 模型评估...")
    metrics = trainer.evaluate(X_test, y_test, feature_names=feature_cols, save_dir=results_dir)
    
    print(f"\n{'#'*70}")
    print("# 保存模型和Scaler")
    print(f"{'#'*70}\n")
    
    trainer.save_model(model_output)
    engineer.save_scaler(scaler_output)
    
    print(f"\n{'#'*70}")
    print("# 训练流程完成!")
    print(f"{'#'*70}\n")
    print(f"训练摘要:")
    print(f"  - 总样本数: {n_samples}")
    print(f"  - 故障比例: {fault_ratio:.1%}")
    print(f"  - 模型类型: {model_type}")
    print(f"  - 测试集准确率: {metrics['accuracy']:.4f}")
    print(f"  - 测试集ROC-AUC: {metrics['roc_auc']:.4f}")
    print(f"\n输出文件:")
    print(f"  - 数据文件: {data_output}")
    print(f"  - 模型文件: {model_output}")
    print(f"  - Scaler文件: {scaler_output}")
    
    return metrics


def predict_pipeline(model_path='models/fault_predictor.pkl',
                     scaler_path='models/scaler.pkl',
                     input_data=None,
                     input_file=None,
                     output_file=None):
    print(f"\n{'#'*70}")
    print("# 工业传感器故障预测系统 - 预测流程")
    print(f"{'#'*70}\n")
    
    if not os.path.exists(model_path) or not os.path.exists(scaler_path):
        print(f"错误: 模型文件不存在!")
        print(f"请先运行训练流程: python main.py train")
        return None
    
    print(f"[1/3] 加载模型...")
    predictor = FaultPredictor(model_path, scaler_path)
    
    print(f"\n[2/3] 执行预测...")
    
    if input_file:
        print(f"从文件读取数据: {input_file}")
        results = predictor.batch_predict_from_file(input_file, output_file)
        print(f"\n预测结果统计:")
        print(f"  总预测数: {len(results)}")
        print(f"  预测为正常: {len(results[results['prediction'] == 0])}")
        print(f"  预测为故障: {len(results[results['prediction'] == 1])}")
        
        if output_file:
            print(f"  结果已保存到: {output_file}")
        
        return results
    
    elif input_data:
        print(f"单样本预测...")
        result = predictor.predict(input_data)
        print(f"\n预测结果:")
        print(predictor.explain_prediction(result[0]))
        return result
    
    else:
        print(f"\n未提供输入数据，运行演示预测...")
        generator = SensorDataGenerator(random_seed=123)
        
        test_cases = [
            ("正常样本", generator.generate_normal_sample(datetime.now())),
            ("过热故障", generator.generate_overheat_fault(datetime.now())),
            ("机械故障", generator.generate_mechanical_fault(datetime.now())),
            ("电气故障", generator.generate_electrical_fault(datetime.now())),
            ("综合故障", generator.generate_combined_fault(datetime.now())),
        ]
        
        all_results = []
        for name, sample in test_cases:
            print(f"\n{'='*60}")
            print(f"测试用例: {name}")
            print(f"{'='*60}")
            print(f"\n传感器数据:")
            for k, v in sample.items():
                if k not in ['timestamp', 'fault', 'fault_type']:
                    print(f"  {k}: {v}")
            
            result = predictor.predict(sample)
            all_results.append({
                'test_case': name,
                'actual_type': sample['fault_type'],
                **result[0]
            })
            
            print(f"\n预测结果:")
            print(predictor.explain_prediction(result[0]))
        
        print(f"\n{'#'*70}")
        print("# 预测流程完成!")
        print(f"{'#'*70}\n")
        
        print(f"预测结果汇总:")
        print(f"{'测试用例':<12} {'实际类型':<12} {'预测结果':<10} {'故障概率':<10} {'风险等级':<10}")
        print("-" * 65)
        for r in all_results:
            print(f"{r['test_case']:<12} {r['actual_type']:<12} {r['label']:<10} {r['fault_probability']:<10.2%} {r['risk_level']:<10}")
        
        return all_results


def interactive_predict(model_path='models/fault_predictor.pkl',
                        scaler_path='models/scaler.pkl'):
    print(f"\n{'#'*70}")
    print("# 工业传感器故障预测系统 - 交互式预测")
    print(f"{'#'*70}\n")
    
    if not os.path.exists(model_path) or not os.path.exists(scaler_path):
        print(f"错误: 模型文件不存在!")
        print(f"请先运行训练流程: python main.py train")
        return
    
    predictor = FaultPredictor(model_path, scaler_path)
    
    print(f"请输入传感器数据:")
    print(f"(默认值为正常运行状态的典型值)\n")
    
    try:
        temperature = float(input(f"  温度 (默认 25.0): ") or "25.0")
        humidity = float(input(f"  湿度 (默认 50.0): ") or "50.0")
        vibration_x = float(input(f"  X轴振动 (默认 0.0): ") or "0.0")
        vibration_y = float(input(f"  Y轴振动 (默认 0.0): ") or "0.0")
        vibration_z = float(input(f"  Z轴振动 (默认 0.0): ") or "0.0")
        current = float(input(f"  电流 (默认 10.0): ") or "10.0")
        voltage = float(input(f"  电压 (默认 220.0): ") or "220.0")
        
        result = predictor.predict_single(
            temperature=temperature,
            humidity=humidity,
            vibration_x=vibration_x,
            vibration_y=vibration_y,
            vibration_z=vibration_z,
            current=current,
            voltage=voltage
        )
        
        print(f"\n预测结果:")
        print(predictor.explain_prediction(result))
        
    except ValueError as e:
        print(f"输入错误: {e}")
        print(f"请输入有效的数值。")


def main():
    parser = argparse.ArgumentParser(
        description='工业传感器故障预测系统',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''
使用示例:
  1. 训练模型:
     python main.py train --samples 10000 --model_type random_forest
  
  2. 运行预测演示:
     python main.py predict
  
  3. 交互式预测:
     python main.py interactive
  
  4. 从文件预测:
     python main.py predict --input_file data/test.csv --output_file results.csv
        '''
    )
    
    subparsers = parser.add_subparsers(dest='command', help='可用命令')
    
    train_parser = subparsers.add_parser('train', help='训练模型')
    train_parser.add_argument('--samples', type=int, default=10000, help='生成样本数 (默认: 10000)')
    train_parser.add_argument('--fault_ratio', type=float, default=0.2, help='故障样本比例 (默认: 0.2)')
    train_parser.add_argument('--boundary_ratio', type=float, default=0.15, help='边界样本比例 (默认: 0.15)')
    train_parser.add_argument('--model_type', type=str, default='random_forest',
                              choices=['random_forest', 'logistic_regression', 'svm'],
                              help='模型类型 (默认: random_forest)')
    train_parser.add_argument('--seed', type=int, default=42, help='随机种子 (默认: 42)')
    train_parser.add_argument('--data_output', type=str, default='data/sensor_data.csv', help='数据输出路径')
    train_parser.add_argument('--model_output', type=str, default='models/fault_predictor.pkl', help='模型输出路径')
    train_parser.add_argument('--scaler_output', type=str, default='models/scaler.pkl', help='Scaler输出路径')
    train_parser.add_argument('--results_dir', type=str, default='results', help='评估结果输出目录 (默认: results)')
    
    predict_parser = subparsers.add_parser('predict', help='进行预测')
    predict_parser.add_argument('--model_path', type=str, default='models/fault_predictor.pkl', help='模型路径')
    predict_parser.add_argument('--scaler_path', type=str, default='models/scaler.pkl', help='Scaler路径')
    predict_parser.add_argument('--input_file', type=str, default=None, help='输入CSV文件')
    predict_parser.add_argument('--output_file', type=str, default=None, help='输出CSV文件')
    
    interactive_parser = subparsers.add_parser('interactive', help='交互式预测')
    interactive_parser.add_argument('--model_path', type=str, default='models/fault_predictor.pkl', help='模型路径')
    interactive_parser.add_argument('--scaler_path', type=str, default='models/scaler.pkl', help='Scaler路径')
    
    args = parser.parse_args()
    
    if args.command == 'train':
        train_pipeline(
            n_samples=args.samples,
            fault_ratio=args.fault_ratio,
            boundary_ratio=args.boundary_ratio,
            model_type=args.model_type,
            data_output=args.data_output,
            model_output=args.model_output,
            scaler_output=args.scaler_output,
            results_dir=args.results_dir,
            random_seed=args.seed
        )
    
    elif args.command == 'predict':
        predict_pipeline(
            model_path=args.model_path,
            scaler_path=args.scaler_path,
            input_file=args.input_file,
            output_file=args.output_file
        )
    
    elif args.command == 'interactive':
        interactive_predict(
            model_path=args.model_path,
            scaler_path=args.scaler_path
        )
    
    else:
        print(f"\n{'#'*70}")
        print("# 工业传感器故障预测系统")
        print(f"{'#'*70}\n")
        print(f"可用命令:")
        print(f"  train      - 训练模型")
        print(f"  predict    - 进行预测")
        print(f"  interactive - 交互式预测")
        print(f"\n使用 python main.py --help 查看详细帮助")
        print(f"或 python main.py <command> --help 查看命令详情")
        
        print(f"\n{'='*70}")
        print(f"运行默认流程: 先训练，再预测演示...")
        print(f"{'='*70}")
        
        train_pipeline()
        predict_pipeline()


if __name__ == "__main__":
    main()
