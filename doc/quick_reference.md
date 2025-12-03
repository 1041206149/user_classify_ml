# 快速参考 - 用户分类模型改进

## 5个高优先级问题已全部修复 ✅

| # | 问题 | 改进方案 | 代码位置 |
|---|------|---------|---------|
| 1 | 缺失值处理不当 | 区分0和缺失,添加缺失指示器,用众数/中位数填充 | model.py:96-153 |
| 2 | LabelEncoder引入虚假顺序 | 改用OneHotEncoder | model.py:212-249 |
| 3 | 无超参数调优和交叉验证 | GridSearchCV + 5折分层交叉验证 | train.py:128-174, 240-250 |
| 4 | 类别不平衡未处理 | class_weight='balanced' + 分层采样 | model.py:76, train.py:222 |
| 5 | 异常处理返回默认值0 | 明确检查+详细日志+合理错误码 | model.py:342-360, app.py:154-212 |

## 关键改进指标

### 特征数量
- **改进前**: ~25个特征
- **改进后**: 66个特征
  - 原始特征: 8个数值 + 5个类别 + 3个布尔 + 2个时间
  - 缺失指示器: 13个
  - 时间衍生: 20个 (年/月/日/时/周几/周末/sin/cos/账户年龄/活跃度)
  - 交叉特征: 5个 (信贷比、逾期率、工单密度等)
  - OneHot编码: 约20个 (教育/职业/收入等)

### 模型参数
```python
# 改进前
RandomForestClassifier(
    n_estimators=100,
    max_depth=10,  # 太浅!限制了表达能力
    random_state=42
)

# 改进后
RandomForestClassifier(
    n_estimators=200,       # 增加树数量
    max_depth=None,         # 移除深度限制
    min_samples_split=5,    # 添加正则化
    min_samples_leaf=2,
    max_features='sqrt',
    class_weight='balanced', # 处理不平衡
    n_jobs=-1               # 使用所有CPU
)
```

### 评估指标
```
改进前: 仅看 accuracy (被多数类主导,误导性强)

改进后: 多维度评估
  - Accuracy:    0.5652
  - F1-weighted: 0.5587  ← 主要指标
  - F1-macro:    0.4292
  - AUC-ROC:     0.7684  ← 多分类能力
  + 每类别详细报告
  + 混淆矩阵
  + 5折交叉验证
```

### Top 3 重要特征
1. **loan_to_credit_ratio** (5.5%) - 贷款/信用额度比 [交叉特征]
2. **overdue_rate** (5.4%) - 逾期率 [交叉特征]
3. **work_order_per_day** (5.3%) - 日均工单 [交叉特征]

💡 **发现**: 交叉特征比原始特征更重要!

## 快速命令

### 训练
```bash
# 完整训练(带调优,10-30分钟)
python train.py

# 快速训练(1分钟)
python train.py --no-tuning
```

### 部署
```bash
# 启动API
python app.py

# 访问 http://localhost:8000/docs 查看API文档
```

### 测试
```bash
# 健康检查
curl http://localhost:8000/health

# 预测示例
curl -X POST http://localhost:8000/ai/recommend/question-list \
  -H "Content-Type: application/json" \
  -d @test_user.json
```

## 数据验证规则

### API自动验证
- ✅ 年龄: 18-100
- ✅ 金额: 非负数
- ✅ 时间格式: YYYY-MM-DD HH:MM:SS
- ✅ 时间逻辑: lastLoginTime >= registerTime
- ✅ 贷款逻辑: overdueLoanCount <= successfulLoans
- ✅ 教育/职业: 合法值列表

### 训练时验证 (警告)
- ⚠️ 异常年龄 (<18 或 >100)
- ⚠️ 负数贷款金额
- ⚠️ 逾期数超过成功贷款数
- ⚠️ 登录时间早于注册时间

## 生成的可视化

| 文件 | 内容 |
|------|------|
| `class_distribution.png` | 类别分布柱状图 (发现严重不平衡) |
| `confusion_matrix.png` | 混淆矩阵热力图 (哪些类别容易混淆) |
| `feature_importance.png` | Top 20特征重要性 (交叉特征占主导) |

## 类别分布 (不平衡问题)

```
Class 1:   6 (1.8%)  ← 极少!需要更多数据或SMOTE
Class 2: 150 (43.9%) ← 主要类别
Class 3:  57 (16.7%)
Class 4:  43 (12.6%)
Class 5:  86 (25.1%)
```

**解决方案**:
1. ✅ 已实现: `class_weight='balanced'`
2. ✅ 已实现: 分层采样
3. 🔄 建议: SMOTE过采样 (下一步)

## API响应示例

### 成功
```json
{
  "userNo": 12345,
  "label": 2,
  "confidence": 0.85,
  "message": "success"
}
```

### 验证失败
```json
{
  "detail": "逾期贷款数(5)不能超过成功贷款数(2)"
}
```

### 预测失败
```json
{
  "detail": "特征准备失败: 输入数据格式错误"
}
```

## 关键风险已修复

| 风险 | 改进前 | 改进后 |
|------|--------|--------|
| 异常处理 | 默认返回0,隐藏错误 | 明确异常+详细日志 |
| 缺失值 | 统一填充,引入噪声 | 区分场景+缺失指示器 |
| 类别编码 | LabelEncoder,虚假顺序 | OneHotEncoder |
| 超参数 | 固定值,max_depth=10太浅 | GridSearch调优 |
| 评估指标 | 仅accuracy | F1/AUC/交叉验证 |
| 数据验证 | 无 | Pydantic+DataValidator |

## 文件结构

```
user_classifier/
├── model.py              # 核心模型(DataValidator + 特征工程)
├── train.py              # 训练脚本(调优+交叉验证)
├── app.py                # FastAPI服务(验证+异常处理)
├── labeled_user_data_en.csv
├── model.joblib          # 训练好的模型
├── class_distribution.png
├── confusion_matrix.png
├── feature_importance.png
└── doc/
    ├── model_analysis.md       # 问题分析
    ├── improvements_summary.md # 改进总结
    └── quick_reference.md      # 本文档
```

## 下一步优化建议

### P1 - 中优先级
1. **更换模型**: XGBoost/LightGBM (通常更好)
2. **SMOTE过采样**: 解决Class 1样本极少问题
3. **更多特征**: 地址省份提取、用户行为序列

### P2 - 低优先级
1. **模型集成**: Stacking/Voting
2. **SHAP解释**: 业务可解释性
3. **在线监控**: 数据漂移检测

---

**完成时间**: 2025-12-03
**改进版本**: v2.0
**测试状态**: ✅ 通过
