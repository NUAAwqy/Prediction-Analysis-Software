"""
数据预处理工具类
处理缺失值、异常值、归一化等
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from sklearn.impute import SimpleImputer

class DataProcessor:
    def __init__(self):
        self.scaler = None
        self.imputer = None
        
    def process(self, df, options):
        """
        数据预处理主函数
        
        options参数：
        - missing_value_strategy: 'mean', 'median', 'mode', 'drop'
        - scaling_method: 'standard', 'minmax', 'robust', 'none'
        - remove_outliers: True/False
        - outlier_method: 'zscore', 'iqr'
        """
        df_processed = df.copy()
        
        # 1. 处理缺失值
        missing_strategy = options.get('missing_value_strategy', 'mean')
        if missing_strategy == 'drop':
            df_processed = df_processed.dropna()
        elif missing_strategy in ['mean', 'median', 'most_frequent']:
            numeric_cols = df_processed.select_dtypes(include=[np.number]).columns
            if len(numeric_cols) > 0:
                self.imputer = SimpleImputer(strategy=missing_strategy)
                df_processed[numeric_cols] = self.imputer.fit_transform(df_processed[numeric_cols])
        
        # 2. 移除异常值
        if options.get('remove_outliers', False):
            outlier_method = options.get('outlier_method', 'zscore')
            df_processed = self.remove_outliers(df_processed, method=outlier_method)
        
        # 3. 数据标准化/归一化
        scaling_method = options.get('scaling_method', 'standard')
        if scaling_method != 'none':
            numeric_cols = df_processed.select_dtypes(include=[np.number]).columns
            if len(numeric_cols) > 0:
                if scaling_method == 'standard':
                    self.scaler = StandardScaler()
                elif scaling_method == 'minmax':
                    self.scaler = MinMaxScaler()
                elif scaling_method == 'robust':
                    self.scaler = RobustScaler()
                
                df_processed[numeric_cols] = self.scaler.fit_transform(df_processed[numeric_cols])
        
        return df_processed
    
    def remove_outliers(self, df, method='zscore', threshold=3):
        """移除异常值"""
        df_clean = df.copy()
        numeric_cols = df_clean.select_dtypes(include=[np.number]).columns
        
        if method == 'zscore':
            # Z-score方法
            for col in numeric_cols:
                z_scores = np.abs((df_clean[col] - df_clean[col].mean()) / df_clean[col].std())
                df_clean = df_clean[z_scores < threshold]
        
        elif method == 'iqr':
            # IQR方法
            for col in numeric_cols:
                Q1 = df_clean[col].quantile(0.25)
                Q3 = df_clean[col].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR
                df_clean = df_clean[(df_clean[col] >= lower_bound) & (df_clean[col] <= upper_bound)]
        
        return df_clean
    
    def normalize_column(self, series, method='minmax'):
        """单列归一化"""
        if method == 'minmax':
            min_val = series.min()
            max_val = series.max()
            return (series - min_val) / (max_val - min_val) if max_val != min_val else series
        elif method == 'zscore':
            mean_val = series.mean()
            std_val = series.std()
            return (series - mean_val) / std_val if std_val != 0 else series
        return series 