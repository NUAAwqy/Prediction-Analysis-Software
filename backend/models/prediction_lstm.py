"""
基于长短期记忆网络(LSTM)的剩余寿命预测模型
使用PyTorch LSTM处理时序数据进行寿命预测
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import joblib

class LSTMModel(nn.Module):
    """PyTorch LSTM模型"""
    def __init__(self, input_dim, lstm_units, dropout_rate=0.2):
        super(LSTMModel, self).__init__()
        
        self.lstm_layers = nn.ModuleList()
        prev_dim = input_dim
        
        # 构建LSTM层
        for i, units in enumerate(lstm_units):
            self.lstm_layers.append(nn.LSTM(prev_dim, units, batch_first=True))
            prev_dim = units
        
        self.dropout = nn.Dropout(dropout_rate)
        self.fc1 = nn.Linear(lstm_units[-1], 32)
        self.fc2 = nn.Linear(32, 16)
        self.output = nn.Linear(16, 1)
        self.relu = nn.ReLU()
        
    def forward(self, x):
        # LSTM层
        for lstm in self.lstm_layers:
            x, _ = lstm(x)
            x = self.dropout(x)
        
        # 取最后一个时间步的输出
        x = x[:, -1, :]
        
        # 全连接层
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.output(x)
        
        return x

class PredictionLSTM:
    def __init__(self):
        self.model = None
        self.scaler_X = StandardScaler()
        self.scaler_y = StandardScaler()
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.history = {'loss': [], 'mae': [], 'val_loss': [], 'val_mae': []}
        self.sequence_length = 10
        
    def create_sequences(self, X, y, sequence_length):
        """创建时序序列数据"""
        X_seq, y_seq = [], []
        
        for i in range(len(X) - sequence_length):
            X_seq.append(X[i:i+sequence_length])
            y_seq.append(y[i+sequence_length])
        
        return np.array(X_seq), np.array(y_seq)
    
    def train(self, X, y, params=None):
        """训练模型"""
        if params is None:
            params = {}
        
        # 数据预处理
        X = X.select_dtypes(include=[np.number]).fillna(0)
        y = np.array(y).reshape(-1, 1)
        
        # 特征标准化
        X_scaled = self.scaler_X.fit_transform(X)
        y_scaled = self.scaler_y.fit_transform(y)
        
        # 创建时序序列
        self.sequence_length = params.get('sequence_length', 10)
        X_seq, y_seq = self.create_sequences(X_scaled, y_scaled.flatten(), self.sequence_length)
        
        if len(X_seq) == 0:
            raise ValueError("数据量不足以创建时序序列")
        
        # 数据分割
        test_size = params.get('test_size', 0.2)
        X_train, X_test, y_train, y_test = train_test_split(
            X_seq, y_seq, test_size=test_size, random_state=42
        )
        
        # 转换为PyTorch张量
        X_train_tensor = torch.FloatTensor(X_train).to(self.device)
        y_train_tensor = torch.FloatTensor(y_train).unsqueeze(1).to(self.device)
        X_test_tensor = torch.FloatTensor(X_test).to(self.device)
        y_test_tensor = torch.FloatTensor(y_test).unsqueeze(1).to(self.device)
        
        # 创建数据加载器
        batch_size = params.get('batch_size', 32)
        train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        
        # 构建模型
        lstm_units = params.get('lstm_units', [64, 32])
        dropout_rate = params.get('dropout_rate', 0.2)
        input_dim = X_train.shape[2]
        
        self.model = LSTMModel(input_dim, lstm_units, dropout_rate).to(self.device)
        
        # 定义损失函数和优化器
        criterion = nn.MSELoss()
        learning_rate = params.get('learning_rate', 0.001)
        optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)
        
        # 训练
        epochs = params.get('epochs', 100)
        patience = 15
        best_val_loss = float('inf')
        patience_counter = 0
        
        for epoch in range(epochs):
            # 训练模式
            self.model.train()
            train_loss = 0.0
            train_mae = 0.0
            
            for batch_X, batch_y in train_loader:
                optimizer.zero_grad()
                outputs = self.model(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item()
                train_mae += torch.mean(torch.abs(outputs - batch_y)).item()
            
            # 验证
            self.model.eval()
            with torch.no_grad():
                val_outputs = self.model(X_test_tensor)
                val_loss = criterion(val_outputs, y_test_tensor).item()
                val_mae = torch.mean(torch.abs(val_outputs - y_test_tensor)).item()
            
            # 记录历史
            self.history['loss'].append(train_loss / len(train_loader))
            self.history['mae'].append(train_mae / len(train_loader))
            self.history['val_loss'].append(val_loss)
            self.history['val_mae'].append(val_mae)
            
            # Early stopping
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    break
        
        # 预测
        self.model.eval()
        with torch.no_grad():
            y_pred_tensor = self.model(X_test_tensor)
            y_pred = y_pred_tensor.cpu().numpy()
        
        # 反标准化
        y_test_original = self.scaler_y.inverse_transform(y_test.reshape(-1, 1))
        y_pred_original = self.scaler_y.inverse_transform(y_pred)
        
        # 计算评估指标
        mse = mean_squared_error(y_test_original, y_pred_original)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_test_original, y_pred_original)
        r2 = r2_score(y_test_original, y_pred_original)
        
        # 计算MAPE (Mean Absolute Percentage Error)
        mape = np.mean(np.abs((y_test_original - y_pred_original) / (y_test_original + 1e-8))) * 100
        
        results = {
            'algorithm': 'LSTM',
            'mse': float(mse),
            'rmse': float(rmse),
            'mae': float(mae),
            'r2_score': float(r2),
            'mape': float(mape),
            'sequence_length': int(self.sequence_length),
            'training_history': {
                'loss': [float(x) for x in self.history['loss']],
                'mae': [float(x) for x in self.history['mae']],
                'val_loss': [float(x) for x in self.history['val_loss']],
                'val_mae': [float(x) for x in self.history['val_mae']]
            }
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
        
        # 创建序列（如果数据不足，使用填充）
        if len(X_scaled) < self.sequence_length:
            padding = np.zeros((self.sequence_length - len(X_scaled), X_scaled.shape[1]))
            X_scaled = np.vstack([padding, X_scaled])
        
        # 取最后sequence_length个时间步
        X_seq = X_scaled[-self.sequence_length:].reshape(1, self.sequence_length, -1)
        
        # 转换为张量
        X_tensor = torch.FloatTensor(X_seq).to(self.device)
        
        # 预测
        self.model.eval()
        with torch.no_grad():
            predictions = self.model(X_tensor)
        
        # 反标准化
        predictions_np = predictions.cpu().numpy()
        predictions_original = self.scaler_y.inverse_transform(predictions_np)
        
        results = {
            'predictions': predictions_original.flatten().tolist(),
            'remaining_life': float(predictions_original[0, 0])
        }
        
        return results
    
    def save(self, filepath):
        """保存模型"""
        # 保存PyTorch模型
        model_path = filepath.replace('.pkl', '_model.pth')
        torch.save(self.model.state_dict(), model_path)
        
        # 保存其他组件
        components = {
            'scaler_X': self.scaler_X,
            'scaler_y': self.scaler_y,
            'sequence_length': self.sequence_length,
            'model_path': model_path,
            'input_dim': self.model.lstm_layers[0].input_size,
            'lstm_units': [lstm.hidden_size for lstm in self.model.lstm_layers]
        }
        joblib.dump(components, filepath)
    
    def load(self, filepath):
        """加载模型"""
        # 加载其他组件
        components = joblib.load(filepath)
        self.scaler_X = components['scaler_X']
        self.scaler_y = components['scaler_y']
        self.sequence_length = components['sequence_length']
        
        # 重建并加载PyTorch模型
        model_path = components['model_path']
        input_dim = components['input_dim']
        lstm_units = components['lstm_units']
        
        self.model = LSTMModel(input_dim, lstm_units).to(self.device)
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model.eval() 