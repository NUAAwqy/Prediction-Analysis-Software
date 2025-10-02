"""
基于人工神经网络(ANN)的故障诊断模型
使用PyTorch实现的多层感知器进行故障分类
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import joblib
import json

class ANNModel(nn.Module):
    """PyTorch神经网络模型"""
    def __init__(self, input_dim, hidden_layers, num_classes, dropout_rate=0.3):
        super(ANNModel, self).__init__()
        
        layers = []
        prev_dim = input_dim
        
        # 构建隐藏层
        for i, hidden_dim in enumerate(hidden_layers):
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout_rate))
            prev_dim = hidden_dim
        
        # 输出层
        layers.append(nn.Linear(prev_dim, num_classes))
        
        self.network = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.network(x)

class DiagnosisANN:
    def __init__(self):
        self.model = None
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.history = {'loss': [], 'accuracy': [], 'val_loss': [], 'val_accuracy': []}
        
    def train(self, X, y, params=None):
        """训练模型"""
        if params is None:
            params = {}
        
        # 数据预处理
        X = X.select_dtypes(include=[np.number]).fillna(0)
        
        # 标签编码
        y_encoded = self.label_encoder.fit_transform(y)
        num_classes = len(np.unique(y_encoded))
        
        # 数据分割
        test_size = params.get('test_size', 0.2)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y_encoded, test_size=test_size, random_state=42
        )
        
        # 特征标准化
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # 转换为PyTorch张量
        X_train_tensor = torch.FloatTensor(X_train_scaled).to(self.device)
        y_train_tensor = torch.LongTensor(y_train).to(self.device)
        X_test_tensor = torch.FloatTensor(X_test_scaled).to(self.device)
        y_test_tensor = torch.LongTensor(y_test).to(self.device)
        
        # 创建数据加载器
        batch_size = params.get('batch_size', 32)
        train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        
        # 构建模型
        hidden_layers = params.get('hidden_layers', [64, 32, 16])
        dropout_rate = params.get('dropout_rate', 0.3)
        self.model = ANNModel(X_train_scaled.shape[1], hidden_layers, num_classes, dropout_rate).to(self.device)
        
        # 定义损失函数和优化器
        criterion = nn.CrossEntropyLoss()
        learning_rate = params.get('learning_rate', 0.001)
        optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)
        
        # 训练
        epochs = params.get('epochs', 100)
        patience = 10
        best_val_loss = float('inf')
        patience_counter = 0
        
        for epoch in range(epochs):
            # 训练模式
            self.model.train()
            train_loss = 0.0
            train_correct = 0
            train_total = 0
            
            for batch_X, batch_y in train_loader:
                optimizer.zero_grad()
                outputs = self.model(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                train_total += batch_y.size(0)
                train_correct += (predicted == batch_y).sum().item()
            
            # 验证
            self.model.eval()
            with torch.no_grad():
                val_outputs = self.model(X_test_tensor)
                val_loss = criterion(val_outputs, y_test_tensor).item()
                _, val_predicted = torch.max(val_outputs.data, 1)
                val_accuracy = (val_predicted == y_test_tensor).sum().item() / len(y_test_tensor)
            
            # 记录历史
            train_accuracy = train_correct / train_total
            self.history['loss'].append(train_loss / len(train_loader))
            self.history['accuracy'].append(train_accuracy)
            self.history['val_loss'].append(val_loss)
            self.history['val_accuracy'].append(val_accuracy)
            
            # Early stopping
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    break
        
        # 最终评估
        self.model.eval()
        with torch.no_grad():
            y_pred_tensor = self.model(X_test_tensor)
            _, y_pred_classes = torch.max(y_pred_tensor, 1)
            y_pred = y_pred_classes.cpu().numpy()
        
        # 计算评估指标
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
        recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
        f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
        cm = confusion_matrix(y_test, y_pred)
        
        results = {
            'algorithm': 'ANN',
            'accuracy': float(accuracy),
            'precision': float(precision),
            'recall': float(recall),
            'f1_score': float(f1),
            'confusion_matrix': cm.tolist(),
            'num_classes': int(num_classes),
            'class_labels': self.label_encoder.classes_.tolist(),
            'training_history': {
                'loss': [float(x) for x in self.history['loss']],
                'accuracy': [float(x) for x in self.history['accuracy']],
                'val_loss': [float(x) for x in self.history['val_loss']],
                'val_accuracy': [float(x) for x in self.history['val_accuracy']]
            }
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
        
        # 转换为张量
        X_tensor = torch.FloatTensor(X_scaled).to(self.device)
        
        # 预测
        self.model.eval()
        with torch.no_grad():
            outputs = self.model(X_tensor)
            probabilities = torch.softmax(outputs, dim=1)
            _, predicted = torch.max(outputs, 1)
        
        # 转换回CPU并解码
        pred_classes = predicted.cpu().numpy()
        pred_probs = probabilities.cpu().numpy()
        pred_labels = self.label_encoder.inverse_transform(pred_classes)
        
        results = {
            'predictions': pred_labels.tolist(),
            'probabilities': np.max(pred_probs, axis=1).tolist(),
            'class_probabilities': pred_probs.tolist()
        }
        
        return results
    
    def save(self, filepath):
        """保存模型"""
        # 保存PyTorch模型
        model_path = filepath.replace('.pkl', '_model.pth')
        torch.save(self.model.state_dict(), model_path)
        
        # 保存其他组件
        components = {
            'scaler': self.scaler,
            'label_encoder': self.label_encoder,
            'model_path': model_path,
            'input_dim': self.model.network[0].in_features,
            'num_classes': self.model.network[-1].out_features,
            'hidden_layers': [layer.out_features for layer in self.model.network if isinstance(layer, nn.Linear)][:-1]
        }
        joblib.dump(components, filepath)
    
    def load(self, filepath):
        """加载模型"""
        # 加载其他组件
        components = joblib.load(filepath)
        self.scaler = components['scaler']
        self.label_encoder = components['label_encoder']
        
        # 重建并加载PyTorch模型
        model_path = components['model_path']
        hidden_layers = components['hidden_layers']
        input_dim = components['input_dim']
        num_classes = components['num_classes']
        
        self.model = ANNModel(input_dim, hidden_layers, num_classes).to(self.device)
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model.eval() 