"""
数据库管理类
使用SQLite存储系统数据
"""

import sqlite3
import json
from datetime import datetime
import os

class DatabaseManager:
    def __init__(self, db_path='database/system.db'):
        self.db_path = db_path
        os.makedirs(os.path.dirname(db_path) if os.path.dirname(db_path) else '.', exist_ok=True)
        self.init_database()
    
    def get_connection(self):
        """获取数据库连接"""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn
    
    def init_database(self):
        """初始化数据库表"""
        conn = self.get_connection()
        cursor = conn.cursor()
        
        # 数据集表
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS datasets (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                filename TEXT NOT NULL,
                filepath TEXT NOT NULL,
                upload_time TEXT NOT NULL,
                rows INTEGER,
                columns INTEGER,
                metadata TEXT
            )
        ''')
        
        # 训练记录表
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS training_records (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                model_type TEXT NOT NULL,
                algorithm TEXT NOT NULL,
                model_filename TEXT NOT NULL,
                train_time TEXT NOT NULL,
                results TEXT,
                status TEXT DEFAULT 'completed'
            )
        ''')
        
        # 设备表
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS equipment (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                type TEXT,
                model TEXT,
                location TEXT,
                install_date TEXT,
                status TEXT DEFAULT 'normal',
                last_check_time TEXT,
                metadata TEXT
            )
        ''')
        
        # 诊断记录表
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS diagnosis_records (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                equipment_id INTEGER,
                model_id INTEGER,
                diagnosis_time TEXT NOT NULL,
                result TEXT,
                confidence REAL,
                details TEXT,
                FOREIGN KEY (equipment_id) REFERENCES equipment(id),
                FOREIGN KEY (model_id) REFERENCES training_records(id)
            )
        ''')
        
        # 预测记录表
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS prediction_records (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                equipment_id INTEGER,
                model_id INTEGER,
                prediction_time TEXT NOT NULL,
                remaining_life REAL,
                confidence_interval TEXT,
                details TEXT,
                FOREIGN KEY (equipment_id) REFERENCES equipment(id),
                FOREIGN KEY (model_id) REFERENCES training_records(id)
            )
        ''')
        
        conn.commit()
        conn.close()
    
    def save_dataset(self, filename, filepath, metadata):
        """保存数据集信息"""
        conn = self.get_connection()
        cursor = conn.cursor()
        
        cursor.execute('''
            INSERT INTO datasets (filename, filepath, upload_time, rows, columns, metadata)
            VALUES (?, ?, ?, ?, ?, ?)
        ''', (
            filename,
            filepath,
            datetime.now().isoformat(),
            metadata.get('rows', 0),
            metadata.get('columns', 0),
            json.dumps(metadata)
        ))
        
        dataset_id = cursor.lastrowid
        conn.commit()
        conn.close()
        
        return dataset_id
    
    def save_training_record(self, model_type, algorithm, model_filename, results):
        """保存训练记录"""
        conn = self.get_connection()
        cursor = conn.cursor()
        
        cursor.execute('''
            INSERT INTO training_records (model_type, algorithm, model_filename, train_time, results)
            VALUES (?, ?, ?, ?, ?)
        ''', (
            model_type,
            algorithm,
            model_filename,
            datetime.now().isoformat(),
            json.dumps(results)
        ))
        
        record_id = cursor.lastrowid
        conn.commit()
        conn.close()
        
        return record_id
    
    def get_all_models(self):
        """获取所有训练模型"""
        conn = self.get_connection()
        cursor = conn.cursor()
        
        cursor.execute('''
            SELECT id, model_type, algorithm, model_filename, train_time, results, status
            FROM training_records
            ORDER BY train_time DESC
        ''')
        
        models = []
        for row in cursor.fetchall():
            models.append({
                'id': row['id'],
                'model_type': row['model_type'],
                'algorithm': row['algorithm'],
                'model_filename': row['model_filename'],
                'train_time': row['train_time'],
                'results': json.loads(row['results']) if row['results'] else {},
                'status': row['status']
            })
        
        conn.close()
        return models
    
    def get_all_datasets(self):
        """获取所有数据集"""
        conn = self.get_connection()
        cursor = conn.cursor()
        
        cursor.execute('''
            SELECT id, filename, filepath, upload_time, rows, columns, metadata
            FROM datasets
            ORDER BY upload_time DESC
        ''')
        
        datasets = []
        for row in cursor.fetchall():
            datasets.append({
                'id': row['id'],
                'filename': row['filename'],
                'filepath': row['filepath'],
                'upload_time': row['upload_time'],
                'rows': row['rows'],
                'columns': row['columns'],
                'metadata': json.loads(row['metadata']) if row['metadata'] else {}
            })
        
        conn.close()
        return datasets
    
    def add_equipment(self, equipment_data):
        """添加设备"""
        conn = self.get_connection()
        cursor = conn.cursor()
        
        cursor.execute('''
            INSERT INTO equipment (name, type, model, location, install_date, status, last_check_time, metadata)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        ''', (
            equipment_data.get('name'),
            equipment_data.get('type'),
            equipment_data.get('model'),
            equipment_data.get('location'),
            equipment_data.get('install_date'),
            equipment_data.get('status', 'normal'),
            datetime.now().isoformat(),
            json.dumps(equipment_data.get('metadata', {}))
        ))
        
        equipment_id = cursor.lastrowid
        conn.commit()
        conn.close()
        
        return equipment_id
    
    def get_all_equipment(self):
        """获取所有设备"""
        conn = self.get_connection()
        cursor = conn.cursor()
        
        cursor.execute('''
            SELECT id, name, type, model, location, install_date, status, last_check_time, metadata
            FROM equipment
            ORDER BY name
        ''')
        
        equipment_list = []
        for row in cursor.fetchall():
            equipment_list.append({
                'id': row['id'],
                'name': row['name'],
                'type': row['type'],
                'model': row['model'],
                'location': row['location'],
                'install_date': row['install_date'],
                'status': row['status'],
                'last_check_time': row['last_check_time'],
                'metadata': json.loads(row['metadata']) if row['metadata'] else {}
            })
        
        conn.close()
        return equipment_list
    
    def get_statistics(self):
        """获取系统统计信息"""
        conn = self.get_connection()
        cursor = conn.cursor()
        
        # 数据集数量
        cursor.execute('SELECT COUNT(*) as count FROM datasets')
        dataset_count = cursor.fetchone()['count']
        
        # 模型数量
        cursor.execute('SELECT COUNT(*) as count FROM training_records')
        model_count = cursor.fetchone()['count']
        
        # 设备数量
        cursor.execute('SELECT COUNT(*) as count FROM equipment')
        equipment_count = cursor.fetchone()['count']
        
        # 诊断记录数量
        cursor.execute('SELECT COUNT(*) as count FROM diagnosis_records')
        diagnosis_count = cursor.fetchone()['count']
        
        # 预测记录数量
        cursor.execute('SELECT COUNT(*) as count FROM prediction_records')
        prediction_count = cursor.fetchone()['count']
        
        # 各算法模型数量
        cursor.execute('''
            SELECT algorithm, COUNT(*) as count
            FROM training_records
            GROUP BY algorithm
        ''')
        algorithm_stats = {row['algorithm']: row['count'] for row in cursor.fetchall()}
        
        conn.close()
        
        return {
            'dataset_count': dataset_count,
            'model_count': model_count,
            'equipment_count': equipment_count,
            'diagnosis_count': diagnosis_count,
            'prediction_count': prediction_count,
            'algorithm_stats': algorithm_stats
        } 