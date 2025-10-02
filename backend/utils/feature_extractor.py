"""
特征提取与选择工具类
提供统计特征、时域特征、频域特征等
"""

import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif, chi2
from scipy import stats
from scipy.fft import fft, fftfreq

class FeatureExtractor:
    def __init__(self):
        self.feature_selector = None
        
    def extract(self, df, method='statistical'):
        """
        特征提取主函数
        
        method参数：
        - 'statistical': 统计特征（均值、方差、偏度、峰度等）
        - 'time_domain': 时域特征
        - 'frequency_domain': 频域特征
        - 'all': 所有特征
        """
        features = {}
        feature_names = []
        
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        
        if method in ['statistical', 'all']:
            stat_features = self.extract_statistical_features(df[numeric_cols])
            features.update(stat_features)
            feature_names.extend(list(stat_features.keys()))
        
        if method in ['time_domain', 'all']:
            time_features = self.extract_time_domain_features(df[numeric_cols])
            features.update(time_features)
            feature_names.extend(list(time_features.keys()))
        
        if method in ['frequency_domain', 'all']:
            freq_features = self.extract_frequency_domain_features(df[numeric_cols])
            features.update(freq_features)
            feature_names.extend(list(freq_features.keys()))
        
        return {
            'features': features,
            'feature_names': feature_names,
            'feature_count': len(feature_names)
        }
    
    def extract_statistical_features(self, df):
        """提取统计特征"""
        features = {}
        
        for col in df.columns:
            data = df[col].dropna()
            if len(data) > 0:
                features[f'{col}_mean'] = float(data.mean())
                features[f'{col}_std'] = float(data.std())
                features[f'{col}_var'] = float(data.var())
                features[f'{col}_min'] = float(data.min())
                features[f'{col}_max'] = float(data.max())
                features[f'{col}_median'] = float(data.median())
                features[f'{col}_range'] = float(data.max() - data.min())
                
                # 偏度和峰度
                if len(data) > 2:
                    features[f'{col}_skewness'] = float(stats.skew(data))
                    features[f'{col}_kurtosis'] = float(stats.kurtosis(data))
                
                # 分位数
                features[f'{col}_q25'] = float(data.quantile(0.25))
                features[f'{col}_q75'] = float(data.quantile(0.75))
                features[f'{col}_iqr'] = float(data.quantile(0.75) - data.quantile(0.25))
        
        return features
    
    def extract_time_domain_features(self, df):
        """提取时域特征"""
        features = {}
        
        for col in df.columns:
            data = df[col].dropna().values
            if len(data) > 1:
                # RMS (均方根)
                features[f'{col}_rms'] = float(np.sqrt(np.mean(data**2)))
                
                # 峰值因子
                if np.mean(np.abs(data)) != 0:
                    features[f'{col}_crest_factor'] = float(np.max(np.abs(data)) / np.mean(np.abs(data)))
                
                # 形状因子
                if np.mean(np.abs(data)) != 0:
                    features[f'{col}_shape_factor'] = float(np.sqrt(np.mean(data**2)) / np.mean(np.abs(data)))
                
                # 脉冲因子
                if np.sqrt(np.mean(data**2)) != 0:
                    features[f'{col}_impulse_factor'] = float(np.max(np.abs(data)) / np.sqrt(np.mean(data**2)))
                
                # 裕度因子
                mean_sqrt = np.mean(np.sqrt(np.abs(data)))
                if mean_sqrt != 0:
                    features[f'{col}_clearance_factor'] = float(np.max(np.abs(data)) / (mean_sqrt**2))
        
        return features
    
    def extract_frequency_domain_features(self, df):
        """提取频域特征"""
        features = {}
        
        for col in df.columns:
            data = df[col].dropna().values
            if len(data) > 1:
                # FFT变换
                fft_vals = fft(data)
                fft_mag = np.abs(fft_vals[:len(fft_vals)//2])
                
                if len(fft_mag) > 0:
                    # 频谱均值
                    features[f'{col}_fft_mean'] = float(np.mean(fft_mag))
                    
                    # 频谱标准差
                    features[f'{col}_fft_std'] = float(np.std(fft_mag))
                    
                    # 频谱最大值
                    features[f'{col}_fft_max'] = float(np.max(fft_mag))
                    
                    # 主频率
                    features[f'{col}_dominant_freq_idx'] = float(np.argmax(fft_mag))
                    
                    # 频谱能量
                    features[f'{col}_spectral_energy'] = float(np.sum(fft_mag**2))
        
        return features
    
    def select_features(self, X, y, k=10, method='f_classif'):
        """
        特征选择
        
        method参数：
        - 'f_classif': F检验
        - 'mutual_info': 互信息
        - 'chi2': 卡方检验
        """
        if method == 'f_classif':
            self.feature_selector = SelectKBest(f_classif, k=k)
        elif method == 'mutual_info':
            self.feature_selector = SelectKBest(mutual_info_classif, k=k)
        elif method == 'chi2':
            # 卡方检验要求特征值非负
            X = np.abs(X)
            self.feature_selector = SelectKBest(chi2, k=k)
        
        X_selected = self.feature_selector.fit_transform(X, y)
        selected_indices = self.feature_selector.get_support(indices=True)
        
        return X_selected, selected_indices 