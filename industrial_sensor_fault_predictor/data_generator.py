import numpy as np
import pandas as pd
from datetime import datetime, timedelta


class SensorDataGenerator:
    def __init__(self, random_seed=42):
        np.random.seed(random_seed)
        
        self.normal_params = {
            'temperature': {'mean': 25.0, 'std': 2.0, 'min': 15.0, 'max': 38.0},
            'humidity': {'mean': 50.0, 'std': 10.0, 'min': 20.0, 'max': 85.0},
            'vibration_x': {'mean': 0.0, 'std': 0.3, 'min': -1.5, 'max': 1.5},
            'vibration_y': {'mean': 0.0, 'std': 0.3, 'min': -1.5, 'max': 1.5},
            'vibration_z': {'mean': 0.0, 'std': 0.3, 'min': -1.5, 'max': 1.5},
            'current': {'mean': 10.0, 'std': 0.8, 'min': 7.0, 'max': 13.5},
            'voltage': {'mean': 220.0, 'std': 4.0, 'min': 208.0, 'max': 232.0}
        }
        
        self.fault_params = {
            'overheat': {
                'temperature': {'mean': 38.0, 'std': 4.0, 'min': 34.0, 'max': 52.0},
                'humidity': {'mean': 40.0, 'std': 12.0, 'min': 20.0, 'max': 70.0},
                'current': {'mean': 11.5, 'std': 2.0, 'min': 8.0, 'max': 16.0}
            },
            'mechanical': {
                'vibration_std': {'mean': 1.8, 'std': 0.6, 'min': 1.2, 'max': 3.5},
                'temperature': {'mean': 28.0, 'std': 3.0, 'min': 24.0, 'max': 36.0}
            },
            'electrical': {
                'current': {'mean': 6.0, 'std': 2.5, 'min': 3.0, 'max': 18.0, 'bimodal': True},
                'voltage': {'mean': 210.0, 'std': 12.0, 'min': 190.0, 'max': 250.0, 'bimodal': True}
            },
            'combined': {
                'temperature': {'mean': 42.0, 'std': 5.0, 'min': 36.0, 'max': 55.0},
                'vibration_std': {'mean': 2.2, 'std': 0.8, 'min': 1.5, 'max': 4.0},
                'current': {'mean': 12.0, 'std': 3.0, 'min': 6.0, 'max': 18.0}
            }
        }
        
        self.drift_rates = {
            'temperature': 0.001,
            'humidity': 0.0005,
            'vibration_x': 0.0002,
            'vibration_y': 0.0002,
            'vibration_z': 0.0002,
            'current': 0.0003,
            'voltage': 0.01
        }
        
        self.current_state = None
        self.drift_accumulator = None
        
    def _init_state(self):
        if self.current_state is None:
            self.current_state = {k: v['mean'] for k, v in self.normal_params.items()}
        if self.drift_accumulator is None:
            self.drift_accumulator = {k: 0.0 for k in self.normal_params.keys()}
    
    def _apply_drift(self, value, sensor):
        if self.drift_accumulator is None:
            self._init_state()
        
        drift = np.random.normal(0, self.drift_rates[sensor])
        self.drift_accumulator[sensor] += drift
        self.drift_accumulator[sensor] = np.clip(self.drift_accumulator[sensor], -2.0, 2.0)
        
        return value + self.drift_accumulator[sensor]
    
    def _add_noise(self, value, sensor, noise_level=1.0):
        base_noise = np.random.normal(0, 0.05 * np.abs(value) * noise_level)
        
        if np.random.random() < 0.02:
            spike = np.random.choice([-1, 1]) * np.random.uniform(0.1, 0.5) * np.abs(value)
            base_noise += spike
        
        return value + base_noise
    
    def _apply_autocorrelation(self, value, sensor, alpha=0.7):
        if self.current_state is None:
            self._init_state()
        
        new_value = alpha * self.current_state[sensor] + (1 - alpha) * value
        self.current_state[sensor] = new_value
        return new_value
    
    def generate_normal_sample(self, timestamp, with_variation=True):
        sample = {'timestamp': timestamp}
        
        for sensor, params in self.normal_params.items():
            if with_variation:
                value = np.random.normal(params['mean'], params['std'])
                value = self._apply_drift(value, sensor)
                value = self._apply_autocorrelation(value, sensor)
                value = self._add_noise(value, sensor)
                value = np.clip(value, params['min'], params['max'])
            else:
                value = np.random.normal(params['mean'], params['std'] * 0.5)
                value = np.clip(value, params['min'], params['max'])
            
            sample[sensor] = round(value, 3)
        
        sample['fault'] = 0
        sample['fault_type'] = 'normal'
        return sample
    
    def generate_overheat_fault(self, timestamp):
        sample = {'timestamp': timestamp}
        
        params = self.fault_params['overheat']
        temp = np.random.normal(params['temperature']['mean'], params['temperature']['std'])
        temp = np.clip(temp, params['temperature']['min'], params['temperature']['max'])
        
        if np.random.random() < 0.3:
            temp = np.random.uniform(34.0, 38.0)
        
        sample['temperature'] = round(temp, 3)
        sample['humidity'] = round(np.random.normal(params['humidity']['mean'], params['humidity']['std']), 3)
        sample['humidity'] = np.clip(sample['humidity'], params['humidity']['min'], params['humidity']['max'])
        
        for vib in ['vibration_x', 'vibration_y', 'vibration_z']:
            sample[vib] = round(np.random.normal(0.0, 0.5), 3)
            sample[vib] = np.clip(sample[vib], -2.0, 2.0)
        
        sample['current'] = round(np.random.normal(params['current']['mean'], params['current']['std']), 3)
        sample['current'] = np.clip(sample['current'], params['current']['min'], params['current']['max'])
        sample['voltage'] = round(np.random.normal(218.0, 6.0), 3)
        sample['voltage'] = np.clip(sample['voltage'], 205.0, 230.0)
        
        sample['fault'] = 1
        sample['fault_type'] = 'overheat'
        return sample
    
    def generate_mechanical_fault(self, timestamp):
        sample = {'timestamp': timestamp}
        
        params = self.fault_params['mechanical']
        
        vib_std = np.random.normal(params['vibration_std']['mean'], params['vibration_std']['std'])
        vib_std = np.clip(vib_std, params['vibration_std']['min'], params['vibration_std']['max'])
        
        if np.random.random() < 0.4:
            vib_std = np.random.uniform(1.2, 1.8)
        
        phase = np.random.uniform(0, 2 * np.pi)
        sample['vibration_x'] = round(vib_std * np.sin(phase) + np.random.normal(0, 0.3), 3)
        sample['vibration_y'] = round(vib_std * np.sin(phase + 2*np.pi/3) + np.random.normal(0, 0.3), 3)
        sample['vibration_z'] = round(vib_std * np.sin(phase + 4*np.pi/3) + np.random.normal(0, 0.3), 3)
        
        for vib in ['vibration_x', 'vibration_y', 'vibration_z']:
            sample[vib] = np.clip(sample[vib], -4.0, 4.0)
        
        sample['temperature'] = round(np.random.normal(params['temperature']['mean'], params['temperature']['std']), 3)
        sample['temperature'] = np.clip(sample['temperature'], params['temperature']['min'], params['temperature']['max'])
        
        sample['humidity'] = round(np.random.normal(50.0, 12.0), 3)
        sample['humidity'] = np.clip(sample['humidity'], 25.0, 75.0)
        
        if vib_std > 1.8:
            current_base = 10.5 + (vib_std - 1.8) * 0.8
            sample['current'] = round(np.random.normal(current_base, 1.5), 3)
        else:
            sample['current'] = round(np.random.normal(10.5, 1.2), 3)
        sample['current'] = np.clip(sample['current'], 7.5, 15.0)
        
        sample['voltage'] = round(np.random.normal(220.0, 5.0), 3)
        sample['voltage'] = np.clip(sample['voltage'], 210.0, 230.0)
        
        sample['fault'] = 1
        sample['fault_type'] = 'mechanical'
        return sample
    
    def generate_electrical_fault(self, timestamp):
        sample = {'timestamp': timestamp}
        
        params = self.fault_params['electrical']
        
        if np.random.random() > 0.5:
            sample['current'] = round(np.random.normal(5.5, 2.0), 3)
            sample['current'] = np.clip(sample['current'], 3.0, 8.0)
        else:
            sample['current'] = round(np.random.normal(15.0, 2.0), 3)
            sample['current'] = np.clip(sample['current'], 13.0, 18.0)
        
        if np.random.random() < 0.35:
            sample['current'] = round(np.random.uniform(8.0, 13.0), 3)
        
        if np.random.random() > 0.5:
            sample['voltage'] = round(np.random.normal(205.0, 8.0), 3)
            sample['voltage'] = np.clip(sample['voltage'], 190.0, 215.0)
        else:
            sample['voltage'] = round(np.random.normal(235.0, 8.0), 3)
            sample['voltage'] = np.clip(sample['voltage'], 225.0, 250.0)
        
        if np.random.random() < 0.3:
            sample['voltage'] = round(np.random.uniform(215.0, 225.0), 3)
        
        sample['temperature'] = round(np.random.normal(33.0, 4.0), 3)
        sample['temperature'] = np.clip(sample['temperature'], 26.0, 42.0)
        
        sample['humidity'] = round(np.random.normal(52.0, 12.0), 3)
        sample['humidity'] = np.clip(sample['humidity'], 28.0, 78.0)
        
        for vib in ['vibration_x', 'vibration_y', 'vibration_z']:
            sample[vib] = round(np.random.normal(0.0, 0.6), 3)
            sample[vib] = np.clip(sample[vib], -2.5, 2.5)
        
        sample['fault'] = 1
        sample['fault_type'] = 'electrical'
        return sample
    
    def generate_combined_fault(self, timestamp):
        sample = {'timestamp': timestamp}
        
        params = self.fault_params['combined']
        
        sample['temperature'] = round(np.random.normal(params['temperature']['mean'], params['temperature']['std']), 3)
        sample['temperature'] = np.clip(sample['temperature'], params['temperature']['min'], params['temperature']['max'])
        
        vib_std = np.random.normal(params['vibration_std']['mean'], params['vibration_std']['std'])
        vib_std = np.clip(vib_std, params['vibration_std']['min'], params['vibration_std']['max'])
        
        sample['vibration_x'] = round(np.random.normal(0.0, vib_std), 3)
        sample['vibration_y'] = round(np.random.normal(0.0, vib_std), 3)
        sample['vibration_z'] = round(np.random.normal(0.0, vib_std), 3)
        
        for vib in ['vibration_x', 'vibration_y', 'vibration_z']:
            sample[vib] = np.clip(sample[vib], -5.0, 5.0)
        
        sample['current'] = round(np.random.normal(params['current']['mean'], params['current']['std']), 3)
        sample['current'] = np.clip(sample['current'], params['current']['min'], params['current']['max'])
        
        sample['voltage'] = round(np.random.normal(212.0, 10.0), 3)
        sample['voltage'] = np.clip(sample['voltage'], 195.0, 245.0)
        
        sample['humidity'] = round(np.random.normal(35.0, 12.0), 3)
        sample['humidity'] = np.clip(sample['humidity'], 15.0, 60.0)
        
        sample['fault'] = 1
        sample['fault_type'] = 'combined'
        return sample
    
    def generate_boundary_sample(self, timestamp):
        sample = {'timestamp': timestamp}
        
        boundary_type = np.random.choice([
            'temp_high_normal',
            'vibration_slight',
            'current_edge',
            'multiple_near'
        ])
        
        if boundary_type == 'temp_high_normal':
            sample['temperature'] = round(np.random.uniform(35.0, 39.0), 3)
            sample['humidity'] = round(np.random.normal(45.0, 10.0), 3)
            for vib in ['vibration_x', 'vibration_y', 'vibration_z']:
                sample[vib] = round(np.random.normal(0.0, 0.4), 3)
            sample['current'] = round(np.random.normal(10.5, 1.0), 3)
            sample['voltage'] = round(np.random.normal(220.0, 5.0), 3)
            
            if sample['temperature'] > 37.5 and np.random.random() < 0.3:
                sample['fault'] = 1
                sample['fault_type'] = 'overheat'
            else:
                sample['fault'] = 0
                sample['fault_type'] = 'boundary_normal'
        
        elif boundary_type == 'vibration_slight':
            vib_std = np.random.uniform(1.0, 2.0)
            sample['vibration_x'] = round(np.random.normal(0.0, vib_std), 3)
            sample['vibration_y'] = round(np.random.normal(0.0, vib_std), 3)
            sample['vibration_z'] = round(np.random.normal(0.0, vib_std), 3)
            sample['temperature'] = round(np.random.uniform(26.0, 32.0), 3)
            sample['humidity'] = round(np.random.normal(50.0, 10.0), 3)
            sample['current'] = round(np.random.normal(10.3, 1.0), 3)
            sample['voltage'] = round(np.random.normal(220.0, 4.0), 3)
            
            if vib_std > 1.5 and np.random.random() < 0.4:
                sample['fault'] = 1
                sample['fault_type'] = 'mechanical'
            else:
                sample['fault'] = 0
                sample['fault_type'] = 'boundary_normal'
        
        elif boundary_type == 'current_edge':
            if np.random.random() > 0.5:
                sample['current'] = round(np.random.uniform(7.0, 9.0), 3)
            else:
                sample['current'] = round(np.random.uniform(12.0, 14.0), 3)
            
            if np.random.random() > 0.5:
                sample['voltage'] = round(np.random.uniform(208.0, 212.0), 3)
            else:
                sample['voltage'] = round(np.random.uniform(228.0, 232.0), 3)
            
            sample['temperature'] = round(np.random.uniform(28.0, 35.0), 3)
            sample['humidity'] = round(np.random.normal(52.0, 10.0), 3)
            for vib in ['vibration_x', 'vibration_y', 'vibration_z']:
                sample[vib] = round(np.random.normal(0.0, 0.5), 3)
            
            if (sample['current'] < 7.5 or sample['current'] > 13.5) and np.random.random() < 0.35:
                sample['fault'] = 1
                sample['fault_type'] = 'electrical'
            else:
                sample['fault'] = 0
                sample['fault_type'] = 'boundary_normal'
        
        else:
            sample['temperature'] = round(np.random.uniform(34.0, 38.0), 3)
            vib_std = np.random.uniform(1.2, 1.8)
            sample['vibration_x'] = round(np.random.normal(0.0, vib_std), 3)
            sample['vibration_y'] = round(np.random.normal(0.0, vib_std), 3)
            sample['vibration_z'] = round(np.random.normal(0.0, vib_std), 3)
            sample['current'] = round(np.random.uniform(9.5, 12.5), 3)
            sample['voltage'] = round(np.random.uniform(215.0, 225.0), 3)
            sample['humidity'] = round(np.random.normal(45.0, 10.0), 3)
            
            sample['fault'] = 0
            sample['fault_type'] = 'boundary_normal'
            if np.random.random() < 0.5:
                sample['fault'] = 1
                sample['fault_type'] = 'combined'
        
        for vib in ['vibration_x', 'vibration_y', 'vibration_z']:
            sample[vib] = np.clip(sample[vib], -4.0, 4.0)
        sample['temperature'] = np.clip(sample['temperature'], 15.0, 55.0)
        sample['humidity'] = np.clip(sample['humidity'], 15.0, 85.0)
        sample['current'] = np.clip(sample['current'], 3.0, 18.0)
        sample['voltage'] = np.clip(sample['voltage'], 190.0, 250.0)
        
        return sample
    
    def generate_dataset(self, n_samples=10000, fault_ratio=0.2, 
                        boundary_ratio=0.15, start_time=None):
        if start_time is None:
            start_time = datetime.now() - timedelta(hours=n_samples)
        
        self.current_state = None
        self.drift_accumulator = None
        
        data = []
        
        n_boundary = int(n_samples * boundary_ratio)
        n_fault = int(n_samples * fault_ratio)
        n_normal = n_samples - n_fault - n_boundary
        
        for i in range(n_normal):
            timestamp = start_time + timedelta(seconds=i)
            sample = self.generate_normal_sample(timestamp, with_variation=True)
            data.append(sample)
        
        for i in range(n_boundary):
            timestamp = start_time + timedelta(seconds=n_normal + i)
            sample = self.generate_boundary_sample(timestamp)
            data.append(sample)
        
        fault_types = ['overheat', 'mechanical', 'electrical', 'combined']
        for i in range(n_fault):
            timestamp = start_time + timedelta(seconds=n_normal + n_boundary + i)
            fault_type = np.random.choice(fault_types)
            if fault_type == 'overheat':
                sample = self.generate_overheat_fault(timestamp)
            elif fault_type == 'mechanical':
                sample = self.generate_mechanical_fault(timestamp)
            elif fault_type == 'electrical':
                sample = self.generate_electrical_fault(timestamp)
            else:
                sample = self.generate_combined_fault(timestamp)
            data.append(sample)
        
        indices = np.random.permutation(len(data))
        data = [data[i] for i in indices]
        
        df = pd.DataFrame(data)
        df = df.sort_values('timestamp').reset_index(drop=True)
        
        return df
    
    def save_to_csv(self, df, filepath):
        df.to_csv(filepath, index=False)
        print(f"数据已保存到: {filepath}")
        print(f"数据统计:")
        print(f"  总样本数: {len(df)}")
        print(f"  正常样本: {len(df[df['fault'] == 0])}")
        print(f"  故障样本: {len(df[df['fault'] == 1])}")
        print(f"  故障类型分布:")
        print(df['fault_type'].value_counts())


if __name__ == "__main__":
    generator = SensorDataGenerator(random_seed=42)
    df = generator.generate_dataset(n_samples=10000, fault_ratio=0.2, boundary_ratio=0.15)
    generator.save_to_csv(df, 'data/sensor_data.csv')
