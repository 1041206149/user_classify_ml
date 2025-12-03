# 用户分类模型改进总结

## 完成的高优先级修复 (P0)

### ✅ 1. 修复缺失值处理逻辑

**改进内容**:
- **区分0和缺失**: 对于贷款相关字段(`loanAmount`, `overdueLoanCount`等),0是有意义的业务值,使用整体中位数;对于其他字段(如`creditLimit`, `age`),使用非零值的中位数
- **添加缺失指示器**: 为每个数值和类别特征添加`_missing`字段,让模型学习缺失本身的模式
- **使用众数填充类别**: 类别特征用训练集众数填充,而非固定的"未知"
- **时间缺失用中位数**: 时间字段用中位数时间填充,更合理

**代码位置**: `model.py:96-153`

**效果**: 避免引入噪声,模型能区分"真实为0"和"数据缺失"

---

### ✅ 2. 更换类别编码方式

**改进内容**:
- **从LabelEncoder改为OneHotEncoder**: 避免为无序类别(教育、职业等)引入虚假的顺序关系
- **处理未知类别**: 使用`handle_unknown='ignore'`,预测时遇到训练集未见过的类别会返回全0向量
- **删除第一类避免共线性**: 使用`drop='first'`参数

**代码位置**: `model.py:212-249`

**对比**:
```python
# 旧方法 (LabelEncoder)
教育: 初中=0, 高中=1, 专科=2, 本科=3, 硕士=4  # 暗示硕士>本科,不合理!

# 新方法 (OneHotEncoder)
教育_高中=0/1, 教育_专科=0/1, 教育_本科=0/1, 教育_硕士=0/1  # 独立特征
```

---

### ✅ 3. 添加超参数调优和交叉验证

**改进内容**:

#### 交叉验证
- **分层5折交叉验证**: 使用`StratifiedKFold`,确保每折中类别分布一致
- **多指标评估**: `accuracy`, `f1_weighted`, `f1_macro`
- **代码位置**: `train.py:240-250`

#### 超参数调优
- **GridSearchCV**: 系统搜索最佳参数组合
- **搜索空间**:
  ```python
  {
      'n_estimators': [100, 200, 300],
      'max_depth': [10, 20, None],
      'min_samples_split': [2, 5, 10],
      'min_samples_leaf': [1, 2, 4],
      'max_features': ['sqrt', 'log2']
  }
  ```
- **优化目标**: `f1_weighted` (考虑类别不平衡)
- **代码位置**: `train.py:128-174`

#### 使用方式
```bash
# 带超参数调优(推荐,但较慢)
python train.py

# 不调优(快速测试)
python train.py --no-tuning
```

**效果**:
- 交叉验证结果: `f1_weighted: 0.4622 (+/- 0.0483)`
- 测试集结果: `f1_weighted: 0.5587`

---

### ✅ 4. 处理数据不平衡问题

**改进内容**:

#### 类别分布
```
Class 1:   6 (1.8%)  ← 极度不平衡!
Class 2: 150 (43.9%) ← 占主导
Class 3:  57 (16.7%)
Class 4:  43 (12.6%)
Class 5:  86 (25.1%)
```

#### 解决方案
1. **自动类别权重**: 在RandomForest中设置`class_weight='balanced'`
   ```python
   # model.py:76
   RandomForestClassifier(
       ...
       class_weight='balanced'  # 自动为少数类增加权重
   )
   ```

2. **分层采样**: 训练/测试集划分时使用`stratify=y`
   ```python
   # train.py:222
   train_test_split(..., stratify=y)
   ```

3. **评估指标调整**:
   - 不再仅看`accuracy`(会被多数类主导)
   - 重点关注`f1_weighted`(考虑类别分布)和`f1_macro`(每类同等重要)

**效果**: Class 1虽然样本极少(仅6个),但模型不会完全忽略它

---

### ✅ 5. 修复异常处理和添加数据验证

#### 数据验证器 (DataValidator)

**数值范围验证**: `model.py:17-39`
- 年龄: 18-100
- 贷款金额、信用额度: 非负
- 检测到异常会输出警告

**逻辑一致性验证**: `model.py:42-61`
- 逾期贷款数 ≤ 成功贷款数
- 最后登录时间 ≥ 注册时间

#### API输入验证 (app.py)

**Pydantic验证器**:
```python
# 数值范围 (app.py:33-51)
age: int = Field(..., ge=18, le=100)
creditLimit: float = Field(..., ge=0)

# 时间格式 (app.py:53-60)
@validator('registerTime', 'lastLoginTime')
def validate_datetime(cls, v):
    datetime.strptime(v, "%Y-%m-%d %H:%M:%S")

# 逻辑一致性 (app.py:62-81)
@validator('lastLoginTime')
def validate_login_after_register(cls, v, values):
    if login_dt < register_dt:
        raise ValueError("...")
```

#### 异常处理改进

**旧代码问题** (`model.py:132-135`):
```python
try:
    return self.model.predict(X)
except:
    return np.array([0])  # 危险!隐藏错误并总是返回0
```

**新代码** (`model.py:342-360`, `app.py:154-212`):
```python
# 明确检查输入
if X is None or len(X) == 0:
    raise ValueError("输入数据为空")

# 检查模型状态
if not hasattr(self.model, 'classes_'):
    raise ValueError("模型尚未训练")

# 分层捕获异常,详细日志
try:
    X = model.prepare_features(df, is_training=False)
except Exception as e:
    logger.error(f"特征准备失败: {str(e)}")
    logger.error(traceback.format_exc())
    raise HTTPException(status_code=400, ...)
```

**新增接口**: `app.py:215-264`
- `/health`: 健康检查
- `/model/info`: 查看模型信息

---

## 额外改进

### 增强的时间特征工程 (`model.py:155-185`)
- 基础特征: 年/月/日/时/周几
- **新增**: 是否周末、周期性编码(sin/cos)、账户年龄、活跃度指标

### 交叉特征 (`model.py:187-210`)
- `loan_to_credit_ratio`: 贷款/信用额度比
- `overdue_rate`: 逾期率
- `work_order_per_day`: 日均工单
- `chat_activity`: 聊天活跃度

### 特征重要性分析 (`train.py:260-268`)
```
Top 3 重要特征:
1. loan_to_credit_ratio (5.5%)  ← 交叉特征最重要!
2. overdue_rate (5.4%)
3. work_order_per_day (5.3%)
```

### 综合评估报告 (`train.py:80-125`)
- 多指标评估: accuracy, F1, AUC-ROC
- 每类别详细指标
- 混淆矩阵可视化
- 类别分布图
- 特征重要性图

---

## 训练结果对比

### 改进前 (预估)
- 模型: RandomForest(n_estimators=100, max_depth=10)
- 评估: 仅 accuracy
- 类别不平衡: 未处理
- 特征编码: LabelEncoder

### 改进后
```
特征数量: 66 (增加了缺失指示器、交叉特征、周期性编码)

交叉验证 (5-fold):
- accuracy:    0.4725 (+/- 0.0420)
- f1_weighted: 0.4622 (+/- 0.0483)
- f1_macro:    0.3530 (+/- 0.0665)

测试集:
- accuracy:    0.5652
- f1_weighted: 0.5587
- f1_macro:    0.4292
- AUC-ROC:     0.7684

每类别准确率:
  Class 1: 0.0000  ← 样本太少(仅1个测试样本)
  Class 2: 0.7000  ← 主要类别,表现最好
  Class 3: 0.4167
  Class 4: 0.4444
  Class 5: 0.5294
```

---

## 使用指南

### 训练模型
```bash
# 完整训练(带超参数调优,约10-30分钟)
python train.py

# 快速训练(不调优,约1分钟)
python train.py --no-tuning
```

### 启动API服务
```bash
python app.py
```

### API测试
```bash
# 健康检查
curl http://localhost:8000/health

# 模型信息
curl http://localhost:8000/model/info

# 预测
curl -X POST http://localhost:8000/ai/recommend/question-list \
  -H "Content-Type: application/json" \
  -d '{
    "userNo": 12345,
    "registerTime": "2023-01-01 10:00:00",
    "lastLoginTime": "2024-01-01 15:30:00",
    "creditLimit": 10000.0,
    "loanAmount": 5000.0,
    "age": 30,
    "education": "本科",
    "incomeRange": "6000~10000",
    "isMember": true,
    "isRenewal": false,
    "accountStatus": "正常",
    "successfulLoans": 2,
    "workOrderCount": 1.0,
    "recentChatCount": 5,
    "maritalStatus": "已婚",
    "occupation": "公司员工",
    "isBlacklisted": false,
    "overdueLoanCount": 0.0,
    "normalLoanCount": 2.0
  }'
```

---

## 下一步建议

### 中优先级 (P1)
1. **尝试XGBoost/LightGBM**: 通常在表格数据上表现更好
2. **SMOTE过采样**: 进一步处理Class 1的极度不平衡
3. **更多特征工程**: 地址信息提取、用户行为序列特征

### 低优先级 (P2)
1. **模型集成**: Stacking多个模型
2. **SHAP解释性**: 为业务提供可解释的预测
3. **A/B测试框架**: 在线评估模型效果

---

## 文件清单

### 核心文件
- `model.py` - 模型定义(DataValidator + UserClassificationModel)
- `train.py` - 训练脚本(支持超参数调优和交叉验证)
- `app.py` - FastAPI服务(改进的验证和异常处理)

### 数据和模型
- `labeled_user_data_en.csv` - 训练数据
- `model.joblib` - 训练好的模型

### 生成的报告
- `class_distribution.png` - 类别分布图
- `confusion_matrix.png` - 混淆矩阵
- `feature_importance.png` - 特征重要性图

### 文档
- `doc/model_analysis.md` - 问题分析报告
- `doc/improvements_summary.md` - 本文档
