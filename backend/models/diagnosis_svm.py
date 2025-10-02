"""
基于支持向量机(SVM)的故障诊断模型
使用SVM进行故障分类
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import joblib

class DiagnosisSVM:
    def __init__(self):
        self.model = None
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.best_params = None
        
    def train(self, X, y, params=None):
        """训练模型"""
        if params is None:
            params = {}
        
        # 数据预处理
        X = X.select_dtypes(include=[np.number]).fillna(0)
        
        # 标签编码
        y_encoded = self.label_encoder.fit_transform(y)
        
        # 数据分割
        test_size = params.get('test_size', 0.2)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y_encoded, test_size=test_size, random_state=42
        )
        
        # 特征标准化
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # 获取参数
        kernel = params.get('kernel', 'rbf')
        C = params.get('C', 1.0)
        gamma = params.get('gamma', 'scale')
        use_grid_search = params.get('use_grid_search', False)
        
        if use_grid_search:
            # 网格搜索最优参数
            param_grid = {
                'C': [0.1, 1, 10, 100],
                'gamma': ['scale', 'auto', 0.001, 0.01, 0.1, 1],
                'kernel': ['rbf', 'poly', 'sigmoid']
            }
            
            svm = SVC(random_state=42, probability=True)
            grid_search = GridSearchCV(
                svm, param_grid, cv=5, scoring='accuracy', n_jobs=-1, verbose=0
            )
            grid_search.fit(X_train_scaled, y_train)
            
            self.model = grid_search.best_estimator_
            self.best_params = grid_search.best_params_
        else:
            # 使用指定参数
            self.model = SVC(
                kernel=kernel,
                C=C,
                gamma=gamma,
                random_state=42,
                probability=True
            )
            self.model.fit(X_train_scaled, y_train)
            self.best_params = {'kernel': kernel, 'C': C, 'gamma': gamma}
        
        # 预测
        y_pred = self.model.predict(X_test_scaled)
        
        # 计算评估指标
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
        recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
        f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
        cm = confusion_matrix(y_test, y_pred)
        
        # 获取支持向量信息
        n_support = self.model.n_support_.tolist() if hasattr(self.model, 'n_support_') else []
        
        results = {
            'algorithm': 'SVM',
            'accuracy': float(accuracy),
            'precision': float(precision),
            'recall': float(recall),
            'f1_score': float(f1),
            'confusion_matrix': cm.tolist(),
            'num_classes': int(len(np.unique(y_encoded))),
            'class_labels': self.label_encoder.classes_.tolist(),
            'best_params': self.best_params,
            'n_support_vectors': n_support,
            'total_support_vectors': int(self.model.n_support_.sum()) if hasattr(self.model, 'n_support_') else 0
        }
        
        return results
    
    def predict(self, X):
        """预测故障类型"""
        if self.model is None:
            raise ValueError("模型未训练或未加载")
        
        # 数据预处理
        if isinstance(X, dict):
            X = pd.DataFrame([X])
        elif isinstance(X, list):
            X = pd.DataFrame(X)
        
        X = X.select_dtypes(include=[np.number]).fillna(0)
        X_scaled = self.scaler.transform(X)
        
        # 预测
        pred_classes = self.model.predict(X_scaled)
        pred_proba = self.model.predict_proba(X_scaled)
        
        # 解码标签
        pred_labels = self.label_encoder.inverse_transform(pred_classes)
        
        results = {
            'predictions': pred_labels.tolist(),
            'probabilities': np.max(pred_proba, axis=1).tolist(),
            'class_probabilities': pred_proba.tolist()
        }
        
        return results
    
    def save(self, filepath):
        """保存模型"""
        components = {
            'model': self.model,
            'scaler': self.scaler,
            'label_encoder': self.label_encoder,
            'best_params': self.best_params
        }
        joblib.dump(components, filepath)
    
    def load(self, filepath):
        """加载模型"""
        components = joblib.load(filepath)
        self.model = components['model']
        self.scaler = components['scaler']
        self.label_encoder = components['label_encoder']
        self.best_params = components.get('best_params', None) 