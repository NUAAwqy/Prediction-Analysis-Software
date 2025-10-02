"""
基于随机森林(Random Forest)的剩余寿命预测模型
使用随机森林回归进行寿命预测
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import joblib

class PredictionRF:
    def __init__(self):
        self.model = None
        self.scaler_X = StandardScaler()
        self.scaler_y = StandardScaler()
        self.best_params = None
        self.feature_importances = None
        
    def train(self, X, y, params=None):
        """训练模型"""
        if params is None:
            params = {}
        
        # 数据预处理
        X = X.select_dtypes(include=[np.number]).fillna(0)
        y = np.array(y).reshape(-1, 1)
        
        # 数据分割
        test_size = params.get('test_size', 0.2)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42
        )
        
        # 特征标准化
        X_train_scaled = self.scaler_X.fit_transform(X_train)
        X_test_scaled = self.scaler_X.transform(X_test)
        y_train_scaled = self.scaler_y.fit_transform(y_train)
        
        # 获取参数
        n_estimators = params.get('n_estimators', 100)
        max_depth = params.get('max_depth', None)
        min_samples_split = params.get('min_samples_split', 2)
        min_samples_leaf = params.get('min_samples_leaf', 1)
        use_grid_search = params.get('use_grid_search', False)
        
        if use_grid_search:
            # 网格搜索最优参数
            param_grid = {
                'n_estimators': [50, 100, 200],
                'max_depth': [None, 10, 20, 30],
                'min_samples_split': [2, 5, 10],
                'min_samples_leaf': [1, 2, 4]
            }
            
            rf = RandomForestRegressor(random_state=42, n_jobs=-1)
            grid_search = GridSearchCV(
                rf, param_grid, cv=5, scoring='neg_mean_squared_error', n_jobs=-1, verbose=0
            )
            grid_search.fit(X_train_scaled, y_train_scaled.ravel())
            
            self.model = grid_search.best_estimator_
            self.best_params = grid_search.best_params_
        else:
            # 使用指定参数
            self.model = RandomForestRegressor(
                n_estimators=n_estimators,
                max_depth=max_depth,
                min_samples_split=min_samples_split,
                min_samples_leaf=min_samples_leaf,
                random_state=42,
                n_jobs=-1
            )
            self.model.fit(X_train_scaled, y_train_scaled.ravel())
            self.best_params = {
                'n_estimators': n_estimators,
                'max_depth': max_depth,
                'min_samples_split': min_samples_split,
                'min_samples_leaf': min_samples_leaf
            }
        
        # 特征重要性
        self.feature_importances = self.model.feature_importances_
        
        # 预测
        y_pred_scaled = self.model.predict(X_test_scaled)
        
        # 反标准化
        y_test_original = self.scaler_y.inverse_transform(y_test)
        y_pred_original = self.scaler_y.inverse_transform(y_pred_scaled.reshape(-1, 1))
        
        # 计算评估指标
        mse = mean_squared_error(y_test_original, y_pred_original)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_test_original, y_pred_original)
        r2 = r2_score(y_test_original, y_pred_original)
        
        # 计算MAPE (Mean Absolute Percentage Error)
        mape = np.mean(np.abs((y_test_original - y_pred_original) / (y_test_original + 1e-8))) * 100
        
        # 特征重要性排序
        feature_names = X.columns.tolist() if hasattr(X, 'columns') else [f'feature_{i}' for i in range(X.shape[1])]
        feature_importance_dict = dict(zip(feature_names, self.feature_importances.tolist()))
        sorted_features = sorted(feature_importance_dict.items(), key=lambda x: x[1], reverse=True)
        
        results = {
            'algorithm': 'Random Forest',
            'mse': float(mse),
            'rmse': float(rmse),
            'mae': float(mae),
            'r2_score': float(r2),
            'mape': float(mape),
            'best_params': self.best_params,
            'feature_importances': dict(sorted_features[:10]),  # Top 10 features
            'n_estimators': int(self.model.n_estimators),
            'max_depth': int(self.model.max_depth) if self.model.max_depth else None
        }
        
        return results
    
    def predict(self, X):
        """预测剩余寿命"""
        if self.model is None:
            raise ValueError("模型未训练或未加载")
        
        # 数据预处理
        if isinstance(X, dict):
            X = pd.DataFrame([X])
        elif isinstance(X, list):
            X = pd.DataFrame(X)
        
        X = X.select_dtypes(include=[np.number]).fillna(0)
        X_scaled = self.scaler_X.transform(X)
        
        # 预测
        predictions_scaled = self.model.predict(X_scaled)
        
        # 反标准化
        predictions_original = self.scaler_y.inverse_transform(predictions_scaled.reshape(-1, 1))
        
        # 获取预测区间（基于决策树预测的标准差）
        tree_predictions = np.array([tree.predict(X_scaled) for tree in self.model.estimators_])
        tree_predictions_original = self.scaler_y.inverse_transform(tree_predictions.T)
        std = np.std(tree_predictions_original, axis=1)
        
        results = {
            'predictions': predictions_original.flatten().tolist(),
            'remaining_life': float(predictions_original[0, 0]),
            'confidence_interval': {
                'lower': float(predictions_original[0, 0] - 1.96 * std[0]),
                'upper': float(predictions_original[0, 0] + 1.96 * std[0])
            }
        }
        
        return results
    
    def save(self, filepath):
        """保存模型"""
        components = {
            'model': self.model,
            'scaler_X': self.scaler_X,
            'scaler_y': self.scaler_y,
            'best_params': self.best_params,
            'feature_importances': self.feature_importances
        }
        joblib.dump(components, filepath)
    
    def load(self, filepath):
        """加载模型"""
        components = joblib.load(filepath)
        self.model = components['model']
        self.scaler_X = components['scaler_X']
        self.scaler_y = components['scaler_y']
        self.best_params = components.get('best_params', None)
        self.feature_importances = components.get('feature_importances', None) 