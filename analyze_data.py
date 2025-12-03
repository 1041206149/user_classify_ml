import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# 加载数据
df = pd.read_csv('labeled_user_data_en.csv')

print("=" * 80)
print("数据基本信息")
print("=" * 80)
print(f"总样本数: {len(df)}")
print(f"特征数: {df.shape[1]}")
print()

print("=" * 80)
print("类别分布")
print("=" * 80)
print(df['label'].value_counts().sort_index())
print("\n类别占比:")
print(df['label'].value_counts(normalize=True).sort_index())
print()

print("=" * 80)
print("缺失值统计")
print("=" * 80)
missing_stats = pd.DataFrame({
    'Missing_Count': df.isnull().sum(),
    'Missing_Percentage': (df.isnull().sum() / len(df) * 100).round(2)
})
missing_stats = missing_stats[missing_stats['Missing_Count'] > 0].sort_values('Missing_Count', ascending=False)
print(missing_stats)
print()

print("=" * 80)
print("数值特征中0值分析")
print("=" * 80)
numerical_features = ['creditLimit', 'loanAmount', 'successfulLoans',
                     'workOrderCount', 'recentChatCount', 'overdueLoanCount', 'normalLoanCount']
for col in numerical_features:
    if col in df.columns:
        zero_count = (df[col] == 0).sum()
        zero_pct = (zero_count / len(df) * 100)
        print(f"{col}: {zero_count} ({zero_pct:.2f}%) 为0")
print()

print("=" * 80)
print("类别特征分布")
print("=" * 80)
categorical_features = ['education', 'incomeRange', 'accountStatus', 'maritalStatus', 'occupation']
for col in categorical_features:
    if col in df.columns:
        print(f"\n{col}:")
        print(df[col].value_counts())
        print(f"唯一值数量: {df[col].nunique()}")
