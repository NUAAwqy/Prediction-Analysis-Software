from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import os
import json
import pandas as pd
import numpy as np
from datetime import datetime
from werkzeug.utils import secure_filename

from models.diagnosis_ann import DiagnosisANN
from models.diagnosis_svm import DiagnosisSVM
from models.prediction_lstm import PredictionLSTM
from models.prediction_rf import PredictionRF
from utils.data_processor import DataProcessor
from utils.feature_extractor import FeatureExtractor
from database.db_manager import DatabaseManager

app = Flask(__name__, static_folder='../frontend', static_url_path='')
CORS(app)

# 配置
UPLOAD_FOLDER = 'uploads'
MODEL_FOLDER = 'trained_models'
ALLOWED_EXTENSIONS = {'csv', 'xlsx', 'xls'}

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(MODEL_FOLDER, exist_ok=True)

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MODEL_FOLDER'] = MODEL_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max

# 初始化组件
db_manager = DatabaseManager()
data_processor = DataProcessor()
feature_extractor = FeatureExtractor()

# 模型实例
models = {
    'diagnosis': {
        'ann': DiagnosisANN(),
        'svm': DiagnosisSVM()
    },
    'prediction': {
        'lstm': PredictionLSTM(),
        'rf': PredictionRF()
    }
}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route('/')
def index():
    return send_from_directory('../frontend', 'index.html')

@app.route('/api/upload', methods=['POST'])
def upload_file():
    """数据上传接口"""
    if 'file' not in request.files:
        return jsonify({'error': '没有文件'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': '文件名为空'}), 400
    
    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        # 读取数据预览
        try:
            if filename.endswith('.csv'):
                df = pd.read_csv(filepath)
            else:
                df = pd.read_excel(filepath)
            
            preview = {
                'filename': filename,
                'rows': len(df),
                'columns': len(df.columns),
                'column_names': df.columns.tolist(),
                'preview_data': df.head(10).to_dict('records'),
                'statistics': df.describe().to_dict()
            }
            
            # 保存到数据库
            db_manager.save_dataset(filename, filepath, preview)
            
            return jsonify({
                'message': '文件上传成功',
                'data': preview
            }), 200
            
        except Exception as e:
            return jsonify({'error': f'读取文件失败: {str(e)}'}), 500
    
    return jsonify({'error': '不支持的文件格式'}), 400

@app.route('/api/preprocess', methods=['POST'])
def preprocess_data():
    """数据预处理接口"""
    data = request.json
    filename = data.get('filename')
    options = data.get('options', {})
    
    try:
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        if filename.endswith('.csv'):
            df = pd.read_csv(filepath)
        else:
            df = pd.read_excel(filepath)
        
        # 数据预处理
        df_processed = data_processor.process(df, options)
        
        # 保存处理后的数据
        processed_filename = f"processed_{filename}"
        processed_filepath = os.path.join(app.config['UPLOAD_FOLDER'], processed_filename)
        df_processed.to_csv(processed_filepath, index=False)
        
        return jsonify({
            'message': '数据预处理完成',
            'processed_filename': processed_filename,
            'shape': df_processed.shape,
            'preview': df_processed.head(10).to_dict('records')
        }), 200
        
    except Exception as e:
        return jsonify({'error': f'预处理失败: {str(e)}'}), 500

@app.route('/api/extract_features', methods=['POST'])
def extract_features():
    """特征提取接口"""
    data = request.json
    filename = data.get('filename')
    method = data.get('method', 'statistical')
    
    try:
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        df = pd.read_csv(filepath)
        
        # 特征提取
        features = feature_extractor.extract(df, method)
        
        return jsonify({
            'message': '特征提取完成',
            'features': features,
            'feature_count': len(features['feature_names'])
        }), 200
        
    except Exception as e:
        return jsonify({'error': f'特征提取失败: {str(e)}'}), 500

@app.route('/api/train', methods=['POST'])
def train_model():
    """模型训练接口"""
    data = request.json
    model_type = data.get('model_type')  # 'diagnosis' or 'prediction'
    algorithm = data.get('algorithm')  # 'ann', 'svm', 'lstm', 'rf'
    filename = data.get('filename')
    target_column = data.get('target_column')
    params = data.get('params', {})
    
    try:
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        df = pd.read_csv(filepath)
        
        # 准备训练数据
        X = df.drop(columns=[target_column])
        y = df[target_column]
        
        # 获取模型
        model = models[model_type][algorithm]
        
        # 训练模型
        results = model.train(X, y, params)
        
        # 保存模型
        model_filename = f"{model_type}_{algorithm}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pkl"
        model_path = os.path.join(app.config['MODEL_FOLDER'], model_filename)
        model.save(model_path)
        
        # 保存训练记录
        db_manager.save_training_record(model_type, algorithm, model_filename, results)
        
        return jsonify({
            'message': '模型训练完成',
            'model_filename': model_filename,
            'results': results
        }), 200
        
    except Exception as e:
        return jsonify({'error': f'训练失败: {str(e)}'}), 500

@app.route('/api/diagnose', methods=['POST'])
def diagnose():
    """故障诊断接口"""
    data = request.json
    model_filename = data.get('model_filename')
    algorithm = data.get('algorithm')
    input_data = data.get('input_data')
    
    try:
        model_path = os.path.join(app.config['MODEL_FOLDER'], model_filename)
        
        # 加载模型
        model = models['diagnosis'][algorithm]
        model.load(model_path)
        
        # 执行诊断
        result = model.predict(input_data)
        
        return jsonify({
            'message': '诊断完成',
            'result': result
        }), 200
        
    except Exception as e:
        return jsonify({'error': f'诊断失败: {str(e)}'}), 500

@app.route('/api/predict_life', methods=['POST'])
def predict_life():
    """寿命预测接口"""
    data = request.json
    model_filename = data.get('model_filename')
    algorithm = data.get('algorithm')
    input_data = data.get('input_data')
    
    try:
        model_path = os.path.join(app.config['MODEL_FOLDER'], model_filename)
        
        # 加载模型
        model = models['prediction'][algorithm]
        model.load(model_path)
        
        # 执行预测
        result = model.predict(input_data)
        
        return jsonify({
            'message': '预测完成',
            'result': result
        }), 200
        
    except Exception as e:
        return jsonify({'error': f'预测失败: {str(e)}'}), 500

@app.route('/api/models', methods=['GET'])
def get_models():
    """获取所有已训练模型"""
    try:
        models_list = db_manager.get_all_models()
        return jsonify({
            'models': models_list
        }), 200
    except Exception as e:
        return jsonify({'error': f'获取模型列表失败: {str(e)}'}), 500

@app.route('/api/datasets', methods=['GET'])
def get_datasets():
    """获取所有数据集"""
    try:
        datasets = db_manager.get_all_datasets()
        return jsonify({
            'datasets': datasets
        }), 200
    except Exception as e:
        return jsonify({'error': f'获取数据集列表失败: {str(e)}'}), 500

@app.route('/api/equipment', methods=['GET', 'POST'])
def manage_equipment():
    """设备管理接口"""
    if request.method == 'GET':
        try:
            equipment_list = db_manager.get_all_equipment()
            return jsonify({
                'equipment': equipment_list
            }), 200
        except Exception as e:
            return jsonify({'error': f'获取设备列表失败: {str(e)}'}), 500
    
    elif request.method == 'POST':
        data = request.json
        try:
            equipment_id = db_manager.add_equipment(data)
            return jsonify({
                'message': '设备添加成功',
                'equipment_id': equipment_id
            }), 200
        except Exception as e:
            return jsonify({'error': f'添加设备失败: {str(e)}'}), 500

@app.route('/api/statistics', methods=['GET'])
def get_statistics():
    """获取系统统计信息"""
    try:
        stats = db_manager.get_statistics()
        return jsonify(stats), 200
    except Exception as e:
        return jsonify({'error': f'获取统计信息失败: {str(e)}'}), 500

if __name__ == '__main__':
    print("=" * 60)
    print("故障诊断与寿命预测分析系统")
    print("=" * 60)
    print("系统启动中...")
    print(f"访问地址: http://localhost:5000")
    print("=" * 60)
    app.run(debug=True, host='0.0.0.0', port=5000) 