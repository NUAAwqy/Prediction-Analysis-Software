// API基础URL
const API_BASE = '/api';

// 全局状态
let currentSection = 'dashboard';
let datasets = [];
let models = [];
let equipment = [];

// 初始化
document.addEventListener('DOMContentLoaded', () => {
    initNavigation();
    initUpload();
    initEventListeners();
    loadDashboard();
});

// 导航初始化
function initNavigation() {
    const navItems = document.querySelectorAll('.nav-item');
    navItems.forEach(item => {
        item.addEventListener('click', (e) => {
            e.preventDefault();
            const section = item.dataset.section;
            switchSection(section);
        });
    });
}

// 切换部分
function switchSection(section) {
    // 更新导航状态
    document.querySelectorAll('.nav-item').forEach(item => {
        item.classList.remove('active');
    });
    document.querySelector(`[data-section="${section}"]`).classList.add('active');
    
    // 更新内容区域
    document.querySelectorAll('.content-section').forEach(sec => {
        sec.classList.remove('active');
    });
    document.getElementById(`${section}-section`).classList.add('active');
    
    // 更新标题
    const titles = {
        'dashboard': '系统概览',
        'data': '数据管理',
        'training': '模型训练',
        'diagnosis': '故障诊断',
        'prediction': '寿命预测',
        'equipment': '设备管理',
        'models': '模型管理'
    };
    document.getElementById('page-title').textContent = titles[section];
    
    currentSection = section;
    
    // 加载相应数据
    switch(section) {
        case 'dashboard':
            loadDashboard();
            break;
        case 'data':
            loadDatasets();
            break;
        case 'training':
            loadDatasetsForTraining();
            break;
        case 'diagnosis':
            loadDiagnosisModels();
            break;
        case 'prediction':
            loadPredictionModels();
            break;
        case 'equipment':
            loadEquipment();
            break;
        case 'models':
            loadModels();
            break;
    }
}

// 上传功能初始化
function initUpload() {
    const uploadArea = document.getElementById('uploadArea');
    const fileInput = document.getElementById('fileInput');
    
    uploadArea.addEventListener('click', () => {
        fileInput.click();
    });
    
    fileInput.addEventListener('change', (e) => {
        const file = e.target.files[0];
        if (file) {
            uploadFile(file);
        }
    });
    
    // 拖拽上传
    uploadArea.addEventListener('dragover', (e) => {
        e.preventDefault();
        uploadArea.style.borderColor = 'var(--primary-color)';
    });
    
    uploadArea.addEventListener('dragleave', () => {
        uploadArea.style.borderColor = 'var(--border-color)';
    });
    
    uploadArea.addEventListener('drop', (e) => {
        e.preventDefault();
        uploadArea.style.borderColor = 'var(--border-color)';
        const file = e.dataTransfer.files[0];
        if (file) {
            uploadFile(file);
        }
    });
}

// 事件监听器初始化
function initEventListeners() {
    // 刷新按钮
    document.getElementById('refreshBtn').addEventListener('click', () => {
        switchSection(currentSection);
    });
    
    // 数据预处理
    document.getElementById('preprocessBtn').addEventListener('click', preprocessData);
    
    // 模型训练
    document.getElementById('modelType').addEventListener('change', updateAlgorithmOptions);
    document.getElementById('trainBtn').addEventListener('click', trainModel);
    
    // 故障诊断
    document.getElementById('diagnoseBtn').addEventListener('click', diagnose);
    
    // 寿命预测
    document.getElementById('predictBtn').addEventListener('click', predictLife);
    
    // 设备管理
    document.getElementById('addEquipmentBtn').addEventListener('click', addEquipment);
}

// 上传文件
async function uploadFile(file) {
    const formData = new FormData();
    formData.append('file', file);
    
    showLoading('正在上传文件...');
    
    try {
        const response = await fetch(`${API_BASE}/upload`, {
            method: 'POST',
            body: formData
        });
        
        const data = await response.json();
        
        if (response.ok) {
            showToast('文件上传成功！', 'success');
            loadDatasets();
        } else {
            showToast(data.error || '上传失败', 'error');
        }
    } catch (error) {
        showToast('上传失败: ' + error.message, 'error');
    } finally {
        hideLoading();
    }
}

// 加载仪表板
async function loadDashboard() {
    try {
        const response = await fetch(`${API_BASE}/statistics`);
        const stats = await response.json();
        
        document.getElementById('stat-datasets').textContent = stats.dataset_count || 0;
        document.getElementById('stat-models').textContent = stats.model_count || 0;
        document.getElementById('stat-equipment').textContent = stats.equipment_count || 0;
        document.getElementById('stat-diagnosis').textContent = stats.diagnosis_count || 0;
    } catch (error) {
        console.error('加载统计信息失败:', error);
    }
}

// 加载数据集
async function loadDatasets() {
    try {
        const response = await fetch(`${API_BASE}/datasets`);
        const data = await response.json();
        datasets = data.datasets || [];
        
        // 更新数据集列表
        const datasetList = document.getElementById('datasetList');
        if (datasets.length === 0) {
            datasetList.innerHTML = '<p class="text-muted">暂无数据集</p>';
        } else {
            datasetList.innerHTML = datasets.map(ds => `
                <div class="data-item">
                    <div class="data-item-info">
                        <h4>${ds.filename}</h4>
                        <p>${ds.rows} 行 × ${ds.columns} 列 | 上传时间: ${new Date(ds.upload_time).toLocaleString('zh-CN')}</p>
                    </div>
                </div>
            `).join('');
        }
        
        // 更新下拉选择器
        updateDatasetSelects();
    } catch (error) {
        console.error('加载数据集失败:', error);
    }
}

// 更新数据集选择器
function updateDatasetSelects() {
    const selects = ['datasetSelect', 'trainDatasetSelect'];
    selects.forEach(selectId => {
        const select = document.getElementById(selectId);
        select.innerHTML = '<option value="">请选择数据集</option>' +
            datasets.map(ds => `<option value="${ds.filename}">${ds.filename}</option>`).join('');
    });
}

// 数据预处理
async function preprocessData() {
    const filename = document.getElementById('datasetSelect').value;
    if (!filename) {
        showToast('请选择数据集', 'error');
        return;
    }
    
    const options = {
        missing_value_strategy: document.getElementById('missingStrategy').value,
        scaling_method: document.getElementById('scalingMethod').value,
        remove_outliers: document.getElementById('removeOutliers').checked,
        outlier_method: 'zscore'
    };
    
    showLoading('正在处理数据...');
    
    try {
        const response = await fetch(`${API_BASE}/preprocess`, {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({filename, options})
        });
        
        const data = await response.json();
        
        if (response.ok) {
            showToast('数据预处理完成！', 'success');
            loadDatasets();
        } else {
            showToast(data.error || '预处理失败', 'error');
        }
    } catch (error) {
        showToast('预处理失败: ' + error.message, 'error');
    } finally {
        hideLoading();
    }
}

// 加载数据集用于训练
function loadDatasetsForTraining() {
    loadDatasets();
}

// 更新算法选项
function updateAlgorithmOptions() {
    const modelType = document.getElementById('modelType').value;
    const algorithmSelect = document.getElementById('algorithmSelect');
    
    if (modelType === 'diagnosis') {
        algorithmSelect.innerHTML = `
            <option value="ann">人工神经网络 (ANN)</option>
            <option value="svm">支持向量机 (SVM)</option>
        `;
    } else {
        algorithmSelect.innerHTML = `
            <option value="lstm">长短期记忆网络 (LSTM)</option>
            <option value="rf">随机森林 (RF)</option>
        `;
    }
}

// 训练模型
async function trainModel() {
    const modelType = document.getElementById('modelType').value;
    const algorithm = document.getElementById('algorithmSelect').value;
    const filename = document.getElementById('trainDatasetSelect').value;
    const targetColumn = document.getElementById('targetColumn').value.trim();
    
    if (!filename) {
        showToast('请选择训练数据集', 'error');
        return;
    }
    
    if (!targetColumn) {
        showToast('请输入目标列名称', 'error');
        return;
    }
    
    const params = {
        epochs: parseInt(document.getElementById('epochs').value),
        batch_size: parseInt(document.getElementById('batchSize').value),
        test_size: parseFloat(document.getElementById('testSize').value)
    };
    
    const progressDiv = document.getElementById('trainingProgress');
    progressDiv.innerHTML = '<div class="loading"></div> <span>模型训练中，请稍候...</span>';
    
    try {
        const response = await fetch(`${API_BASE}/train`, {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({
                model_type: modelType,
                algorithm,
                filename,
                target_column: targetColumn,
                params
            })
        });
        
        const data = await response.json();
        
        if (response.ok) {
            showToast('模型训练完成！', 'success');
            displayTrainingResults(data.results);
        } else {
            showToast(data.error || '训练失败', 'error');
            progressDiv.innerHTML = '<p class="text-muted">训练失败</p>';
        }
    } catch (error) {
        showToast('训练失败: ' + error.message, 'error');
        progressDiv.innerHTML = '<p class="text-muted">训练失败</p>';
    }
}

// 显示训练结果
function displayTrainingResults(results) {
    const progressDiv = document.getElementById('trainingProgress');
    
    let html = '<h4>✅ 训练完成</h4><div class="result-display">';
    
    if (results.accuracy !== undefined) {
        // 分类模型结果
        html += `
            <div class="result-item"><span class="result-label">算法:</span> ${results.algorithm}</div>
            <div class="result-item"><span class="result-label">准确率:</span> <span class="result-value">${(results.accuracy * 100).toFixed(2)}%</span></div>
            <div class="result-item"><span class="result-label">精确率:</span> ${(results.precision * 100).toFixed(2)}%</div>
            <div class="result-item"><span class="result-label">召回率:</span> ${(results.recall * 100).toFixed(2)}%</div>
            <div class="result-item"><span class="result-label">F1分数:</span> ${(results.f1_score * 100).toFixed(2)}%</div>
        `;
    } else {
        // 回归模型结果
        html += `
            <div class="result-item"><span class="result-label">算法:</span> ${results.algorithm}</div>
            <div class="result-item"><span class="result-label">均方误差 (MSE):</span> <span class="result-value">${results.mse.toFixed(4)}</span></div>
            <div class="result-item"><span class="result-label">均方根误差 (RMSE):</span> ${results.rmse.toFixed(4)}</div>
            <div class="result-item"><span class="result-label">平均绝对误差 (MAE):</span> ${results.mae.toFixed(4)}</div>
            <div class="result-item"><span class="result-label">R² 分数:</span> ${results.r2_score.toFixed(4)}</div>
        `;
    }
    
    html += '</div>';
    progressDiv.innerHTML = html;
}

// 加载诊断模型
async function loadDiagnosisModels() {
    await loadModels();
    const diagnosisModels = models.filter(m => m.model_type === 'diagnosis');
    
    const select = document.getElementById('diagnosisModelSelect');
    select.innerHTML = '<option value="">请选择模型</option>' +
        diagnosisModels.map((m, idx) => 
            `<option value="${idx}">${m.algorithm} - ${new Date(m.train_time).toLocaleString('zh-CN')}</option>`
        ).join('');
}

// 执行诊断
async function diagnose() {
    const modelIndex = document.getElementById('diagnosisModelSelect').value;
    if (!modelIndex) {
        showToast('请选择诊断模型', 'error');
        return;
    }
    
    const inputText = document.getElementById('diagnosisInput').value.trim();
    if (!inputText) {
        showToast('请输入诊断数据', 'error');
        return;
    }
    
    let inputData;
    try {
        inputData = JSON.parse(inputText);
    } catch (error) {
        showToast('数据格式错误，请输入有效的JSON', 'error');
        return;
    }
    
    const diagnosisModels = models.filter(m => m.model_type === 'diagnosis');
    const model = diagnosisModels[modelIndex];
    
    showLoading('正在诊断...');
    
    try {
        const response = await fetch(`${API_BASE}/diagnose`, {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({
                model_filename: model.model_filename,
                algorithm: model.algorithm,
                input_data: inputData
            })
        });
        
        const data = await response.json();
        
        if (response.ok) {
            displayDiagnosisResult(data.result);
        } else {
            showToast(data.error || '诊断失败', 'error');
        }
    } catch (error) {
        showToast('诊断失败: ' + error.message, 'error');
    } finally {
        hideLoading();
    }
}

// 显示诊断结果
function displayDiagnosisResult(result) {
    const resultDiv = document.getElementById('diagnosisResult');
    
    const prediction = result.predictions[0];
    const probability = result.probabilities[0];
    
    let confidenceClass = 'confidence-high';
    if (probability < 0.7) confidenceClass = 'confidence-medium';
    if (probability < 0.5) confidenceClass = 'confidence-low';
    
    resultDiv.innerHTML = `
        <div class="result-item">
            <span class="result-label">诊断结果:</span>
            <span class="result-value">${prediction}</span>
        </div>
        <div class="result-item">
            <span class="result-label">置信度:</span>
            <span class="result-value ${confidenceClass}">${(probability * 100).toFixed(2)}%</span>
        </div>
    `;
}

// 加载预测模型
async function loadPredictionModels() {
    await loadModels();
    const predictionModels = models.filter(m => m.model_type === 'prediction');
    
    const select = document.getElementById('predictionModelSelect');
    select.innerHTML = '<option value="">请选择模型</option>' +
        predictionModels.map((m, idx) => 
            `<option value="${idx}">${m.algorithm} - ${new Date(m.train_time).toLocaleString('zh-CN')}</option>`
        ).join('');
}

// 执行预测
async function predictLife() {
    const modelIndex = document.getElementById('predictionModelSelect').value;
    if (!modelIndex) {
        showToast('请选择预测模型', 'error');
        return;
    }
    
    const inputText = document.getElementById('predictionInput').value.trim();
    if (!inputText) {
        showToast('请输入预测数据', 'error');
        return;
    }
    
    let inputData;
    try {
        inputData = JSON.parse(inputText);
    } catch (error) {
        showToast('数据格式错误，请输入有效的JSON', 'error');
        return;
    }
    
    const predictionModels = models.filter(m => m.model_type === 'prediction');
    const model = predictionModels[modelIndex];
    
    showLoading('正在预测...');
    
    try {
        const response = await fetch(`${API_BASE}/predict_life`, {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({
                model_filename: model.model_filename,
                algorithm: model.algorithm,
                input_data: inputData
            })
        });
        
        const data = await response.json();
        
        if (response.ok) {
            displayPredictionResult(data.result);
        } else {
            showToast(data.error || '预测失败', 'error');
        }
    } catch (error) {
        showToast('预测失败: ' + error.message, 'error');
    } finally {
        hideLoading();
    }
}

// 显示预测结果
function displayPredictionResult(result) {
    const resultDiv = document.getElementById('predictionResult');
    
    let html = `
        <div class="result-item">
            <span class="result-label">剩余寿命预测:</span>
            <span class="result-value">${result.remaining_life.toFixed(2)} 小时</span>
        </div>
    `;
    
    if (result.confidence_interval) {
        html += `
            <div class="result-item">
                <span class="result-label">预测区间 (95%):</span>
                <span>[${result.confidence_interval.lower.toFixed(2)}, ${result.confidence_interval.upper.toFixed(2)}]</span>
            </div>
        `;
    }
    
    resultDiv.innerHTML = html;
}

// 加载设备
async function loadEquipment() {
    try {
        const response = await fetch(`${API_BASE}/equipment`);
        const data = await response.json();
        equipment = data.equipment || [];
        
        const equipmentList = document.getElementById('equipmentList');
        if (equipment.length === 0) {
            equipmentList.innerHTML = '<p class="text-muted">暂无设备</p>';
        } else {
            equipmentList.innerHTML = equipment.map(eq => `
                <div class="data-item">
                    <div class="data-item-info">
                        <h4>${eq.name}</h4>
                        <p>类型: ${eq.type || 'N/A'} | 型号: ${eq.model || 'N/A'} | 位置: ${eq.location || 'N/A'}</p>
                        <p>状态: <span class="badge badge-${eq.status === 'normal' ? 'success' : 'warning'}">${eq.status}</span></p>
                    </div>
                </div>
            `).join('');
        }
    } catch (error) {
        console.error('加载设备失败:', error);
    }
}

// 添加设备
async function addEquipment() {
    const equipmentData = {
        name: document.getElementById('equipmentName').value.trim(),
        type: document.getElementById('equipmentType').value.trim(),
        model: document.getElementById('equipmentModel').value.trim(),
        location: document.getElementById('equipmentLocation').value.trim(),
        install_date: new Date().toISOString().split('T')[0],
        status: 'normal'
    };
    
    if (!equipmentData.name) {
        showToast('请输入设备名称', 'error');
        return;
    }
    
    try {
        const response = await fetch(`${API_BASE}/equipment`, {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify(equipmentData)
        });
        
        const data = await response.json();
        
        if (response.ok) {
            showToast('设备添加成功！', 'success');
            // 清空表单
            document.getElementById('equipmentName').value = '';
            document.getElementById('equipmentType').value = '';
            document.getElementById('equipmentModel').value = '';
            document.getElementById('equipmentLocation').value = '';
            // 重新加载设备列表
            loadEquipment();
        } else {
            showToast(data.error || '添加失败', 'error');
        }
    } catch (error) {
        showToast('添加失败: ' + error.message, 'error');
    }
}

// 加载模型
async function loadModels() {
    try {
        const response = await fetch(`${API_BASE}/models`);
        const data = await response.json();
        models = data.models || [];
        
        const modelsList = document.getElementById('modelsList');
        if (modelsList) {
            if (models.length === 0) {
                modelsList.innerHTML = '<p class="text-muted">暂无训练模型</p>';
            } else {
                modelsList.innerHTML = models.map(model => {
                    const results = model.results;
                    let metricsHtml = '';
                    
                    if (results.accuracy !== undefined) {
                        metricsHtml = `准确率: ${(results.accuracy * 100).toFixed(2)}%`;
                    } else if (results.r2_score !== undefined) {
                        metricsHtml = `R² 分数: ${results.r2_score.toFixed(4)}`;
                    }
                    
                    return `
                        <div class="data-item">
                            <div class="data-item-info">
                                <h4>${results.algorithm} - ${model.model_type === 'diagnosis' ? '故障诊断' : '寿命预测'}</h4>
                                <p>${metricsHtml} | 训练时间: ${new Date(model.train_time).toLocaleString('zh-CN')}</p>
                                <p><span class="badge badge-${model.status === 'completed' ? 'success' : 'warning'}">${model.status}</span></p>
                            </div>
                        </div>
                    `;
                }).join('');
            }
        }
    } catch (error) {
        console.error('加载模型失败:', error);
    }
}

// Toast通知
function showToast(message, type = 'info') {
    const toast = document.getElementById('toast');
    toast.textContent = message;
    toast.className = `toast ${type} show`;
    
    setTimeout(() => {
        toast.classList.remove('show');
    }, 3000);
}

// 显示加载状态
function showLoading(message) {
    // 可以实现一个全局加载遮罩
    console.log('Loading:', message);
}

// 隐藏加载状态
function hideLoading() {
    console.log('Loading complete');
} 