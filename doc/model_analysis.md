# 用户分类模型问题分析

## 1. 数据预处理问题

### 1.1 缺失值处理不当
**问题位置**: `model.py:31-52`

- **数值特征**: 用中位数填充可能不合理,如 `loanAmount=0` 与缺失的语义不同
- **类别特征**: 统一填充"未知"会引入噪声,特别是 `maritalStatus`, `occupation` 等
- **时间特征**: 用最小/最大值填充不合理,会产生异常时间点
- **布尔特征**: 默认 `False` 可能引入偏差

**建议**:
- 区分"真实为0"和"数据缺失"
- 使用 MICE/KNN 等高级填充方法
- 为缺失值创建指示变量

### 1.2 类别编码问题
**问题位置**: `model.py:66-82`

- 使用 LabelEncoder 对无序类别特征(如职业、教育)编码会引入虚假的顺序关系
- 预测时处理未知类别的方式过于简单 (`map to '未知'`),可能导致信息丢失

**建议**:
- 使用 OneHotEncoder 或 Target Encoding
- 为低频类别单独处理(如合并为"其他")

### 1.3 时间特征工程粗糙
**问题位置**: `model.py:55-64`

- 仅提取年月日时,丢失了更多有价值信息:
  - 周几(用户周末/工作日行为可能不同)
  - 季度、是否月初/月末
  - 注册到现在的总时长
  - 最后登录距今的时间(活跃度)

**建议**: 增加周期性特征(如 sin/cos 编码月份)和活跃度指标

## 2. 数据工程问题

### 2.1 缺少数据验证
**问题位置**: 整个 pipeline

- 没有检测异常值(如年龄=999, 负数贷款金额等)
- 没有业务逻辑验证(如 `overdueLoanCount > successfulLoans`)
- 没有数据分布检查(训练/预测数据分布漂移)

### 2.2 特征工程不足

**当前问题**:
- 缺少交叉特征: 如 `creditLimit/loanAmount` 比例, `overdueLoanCount/successfulLoans` 等
- 缺少聚合特征: 如按年龄段/教育水平的统计特征
- 未利用领域知识: 如信用评分相关的金融指标

### 2.3 数据泄漏风险
**问题位置**: `model.py:91,93`

- StandardScaler 在训练/预测时分别 fit 和 transform,但预测时使用的是训练集的统计量
- 缺少检查标签泄漏的机制(如某些特征与标签强相关)

### 2.4 数据不平衡未处理

- 未检查各类别分布
- 没有采样策略(SMOTE/下采样)
- 评估指标只用了 accuracy,未使用 F1/AUC 等

## 3. 模型选型问题

### 3.1 模型过于简单
**问题位置**: `model.py:13-17`

- RandomForest 是基础模型,在表格数据上可能不如:
  - **XGBoost/LightGBM**: 性能更好,训练更快
  - **CatBoost**: 自动处理类别特征
  - **Neural Networks**: 能捕获复杂非线性关系

### 3.2 缺少模型对比

- 只尝试了一个模型,没有 baseline 对比
- 未尝试集成学习(Stacking/Blending)

### 3.3 超参数固定
**问题位置**: `model.py:13-17`

```python
RandomForestClassifier(
    n_estimators=100,    # 固定值
    max_depth=10,        # 可能过浅,限制了模型表达能力
    random_state=42
)
```

- 参数是硬编码的,没有调优
- `max_depth=10` 可能导致欠拟合

## 4. 训练调参问题

### 4.1 缺少超参数调优
**问题位置**: `train.py:72-73`

- 没有使用 GridSearch/RandomSearch/Optuna
- 没有交叉验证,只用单次划分

**建议**:
```python
from sklearn.model_selection import GridSearchCV

param_grid = {
    'n_estimators': [100, 200, 300],
    'max_depth': [10, 20, 30, None],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4]
}

grid_search = GridSearchCV(
    RandomForestClassifier(random_state=42),
    param_grid,
    cv=5,
    scoring='f1_macro'
)
```

### 4.2 数据划分问题
**问题位置**: `train.py:67-69`

- 仅使用单次 80/20 划分,结果可能不稳定
- 没有使用交叉验证评估泛化能力
- 没有预留验证集用于调参

**建议**: 使用 Stratified K-Fold 交叉验证

### 4.3 评估指标不全面
**问题位置**: `train.py:76-105`

**当前问题**:
- 主要关注 accuracy,在类别不平衡时误导性强
- 虽然有 classification_report,但没有:
  - AUC-ROC (多分类可用 macro/micro avg)
  - PR 曲线
  - 混淆矩阵的详细分析(哪些类容易混淆)

### 4.4 模型可解释性缺失

- 没有特征重要性分析
- 没有 SHAP/LIME 解释
- 无法理解模型决策依据

### 4.5 缺少早停和正则化

- RandomForest 虽然不容易过拟合,但:
  - `max_depth=10` 可能欠拟合
  - 没有分析训练/测试误差曲线
  - 没有学习曲线(样本量 vs 性能)

## 5. 生产环境问题

### 5.1 异常处理不足
**问题位置**: `model.py:132-135`, `app.py:88-123`

```python
def predict(self, X):
    try:
        return self.model.predict(X)
    except:
        return np.array([0])  # 直接返回0可能不合适
```

- 异常捕获过于宽泛,隐藏了真实错误
- 默认返回 label=0 可能造成业务风险

### 5.2 数据校验不足
**问题位置**: `app.py:47-53`

- 仅验证时间格式,未验证:
  - 数值范围(年龄 1-120, 贷款金额 >= 0)
  - 逻辑一致性(`lastLoginTime >= registerTime`)
  - 类别值是否在合法范围内

### 5.3 性能监控缺失

- 没有预测延迟监控
- 没有模型性能降级检测
- 没有数据漂移告警

## 6. 代码质量问题

### 6.1 Magic Number
- `missing_ratio > 0.3` (model.py:115)
- `test_size=0.2` (train.py:68)
- 应提取为配置常量

### 6.2 代码重复
- 特征列表在多处定义(`model.py:19-29`)
- 应使用配置文件统一管理

### 6.3 缺少单元测试
- 没有测试数据预处理逻辑
- 没有测试边界情况

## 优先级修复建议

### 高优先级 (P0)
1. 添加数据验证和异常值处理
2. 修复缺失值处理逻辑(区分0和缺失)
3. 使用更合适的类别编码(OneHot/Target Encoding)
4. 添加超参数调优和交叉验证
5. 检查并处理类别不平衡

### 中优先级 (P1)
1. 更换为 XGBoost/LightGBM
2. 增强时间特征工程
3. 添加交叉特征
4. 完善评估指标(F1, AUC)
5. 添加特征重要性分析

### 低优先级 (P2)
1. 模型集成
2. SHAP 解释性
3. 性能监控
4. 单元测试
5. 重构代码结构

## 关键风险点

1. **生产可靠性**: 异常处理默认返回 0,可能导致大量误判
2. **模型性能**: 固定的浅层参数(`max_depth=10`)限制了表达能力
3. **数据质量**: 缺失值和类别编码处理方式可能引入大量噪声
4. **评估偏差**: 仅用 accuracy 评估,可能掩盖类别不平衡问题