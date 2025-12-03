import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
import joblib
import datetime
import warnings
warnings.filterwarnings('ignore')


class DataValidator:
    """数据验证器"""

    @staticmethod
    def validate_numerical_ranges(df):
        """验证数值范围"""
        errors = []

        # 年龄范围
        if 'age' in df.columns:
            invalid_age = df[(df['age'] < 18) | (df['age'] > 100)]
            if len(invalid_age) > 0:
                errors.append(f"发现 {len(invalid_age)} 条异常年龄记录 (应在 18-100 之间)")

        # 贷款金额不能为负
        if 'loanAmount' in df.columns:
            invalid_loan = df[df['loanAmount'] < 0]
            if len(invalid_loan) > 0:
                errors.append(f"发现 {len(invalid_loan)} 条负数贷款金额")

        # 信用额度不能为负
        if 'creditLimit' in df.columns:
            invalid_credit = df[df['creditLimit'] < 0]
            if len(invalid_credit) > 0:
                errors.append(f"发现 {len(invalid_credit)} 条负数信用额度")

        return errors

    @staticmethod
    def validate_logical_consistency(df):
        """验证逻辑一致性"""
        errors = []

        # 逾期贷款数不应超过成功贷款数
        if 'overdueLoanCount' in df.columns and 'successfulLoans' in df.columns:
            df_clean = df.dropna(subset=['overdueLoanCount', 'successfulLoans'])
            invalid = df_clean[df_clean['overdueLoanCount'] > df_clean['successfulLoans']]
            if len(invalid) > 0:
                errors.append(f"发现 {len(invalid)} 条逾期贷款数超过成功贷款数的记录")

        # 最后登录时间应晚于注册时间
        if 'registerTime' in df.columns and 'lastLoginTime' in df.columns:
            df['registerTime_dt'] = pd.to_datetime(df['registerTime'], errors='coerce')
            df['lastLoginTime_dt'] = pd.to_datetime(df['lastLoginTime'], errors='coerce')
            invalid_time = df[df['lastLoginTime_dt'] < df['registerTime_dt']]
            if len(invalid_time) > 0:
                errors.append(f"发现 {len(invalid_time)} 条最后登录时间早于注册时间的记录")

        return errors


class UserClassificationModel:
    def __init__(self):
        self.standard_scaler = StandardScaler()
        self.onehot_encoder = None
        self.model = RandomForestClassifier(
            n_estimators=200,      # 增加树的数量
            max_depth=None,        # 移除深度限制,让树充分生长
            min_samples_split=5,   # 添加正则化
            min_samples_leaf=2,
            max_features='sqrt',   # 增加随机性
            random_state=42,
            n_jobs=-1,            # 使用所有CPU核心
            class_weight='balanced'  # 自动处理类别不平衡
        )

        # 特征定义
        self.categorical_features = [
            'education', 'incomeRange', 'accountStatus',
            'maritalStatus', 'occupation'
        ]
        self.numerical_features = [
            'creditLimit', 'loanAmount', 'age', 'successfulLoans',
            'workOrderCount', 'recentChatCount', 'overdueLoanCount',
            'normalLoanCount'
        ]
        self.boolean_features = ['isMember', 'isRenewal', 'isBlacklisted']
        self.datetime_features = ['registerTime', 'lastLoginTime']

        # 存储训练时的统计信息
        self.numerical_medians = {}
        self.categorical_modes = {}

    def _handle_missing_values(self, df, is_training=True):
        """改进的缺失值处理"""
        df = df.copy()

        # 1. 数值特征:为每个特征添加缺失指示器,然后用中位数填充
        for col in self.numerical_features:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')

                # 添加缺失指示器(1表示缺失,0表示非缺失)
                df[f'{col}_missing'] = df[col].isnull().astype(int)

                if is_training:
                    # 区分真实的0和缺失值
                    # 对于贷款相关字段,0是有意义的(没有贷款)
                    # 对于其他字段,用非零值的中位数
                    if col in ['loanAmount', 'overdueLoanCount', 'normalLoanCount',
                              'workOrderCount', 'recentChatCount']:
                        # 这些字段0是有意义的,用整体中位数
                        self.numerical_medians[col] = df[col].median()
                    else:
                        # 其他字段用非零值的中位数
                        non_zero_values = df[df[col] > 0][col]
                        if len(non_zero_values) > 0:
                            self.numerical_medians[col] = non_zero_values.median()
                        else:
                            self.numerical_medians[col] = df[col].median()

                df[col].fillna(self.numerical_medians[col], inplace=True)

        # 2. 类别特征:用众数填充,并添加缺失指示器
        for col in self.categorical_features:
            if col in df.columns:
                # 添加缺失指示器
                df[f'{col}_missing'] = df[col].isnull().astype(int)

                if is_training:
                    # 使用众数
                    mode_value = df[col].mode()
                    self.categorical_modes[col] = mode_value[0] if len(mode_value) > 0 else '未知'

                df[col].fillna(self.categorical_modes[col], inplace=True)

        # 3. 布尔特征:缺失值填充为False
        for col in self.boolean_features:
            if col in df.columns:
                df[col].fillna(False, inplace=True)

        # 4. 时间特征处理
        for col in self.datetime_features:
            if col in df.columns:
                df[col] = pd.to_datetime(df[col], errors='coerce')
                # 时间缺失填充为中位数时间
                if df[col].isnull().any():
                    median_time = df[col].median()
                    df[col].fillna(median_time, inplace=True)

        return df

    def _extract_datetime_features(self, df):
        """增强的时间特征工程"""
        df = df.copy()

        for col in self.datetime_features:
            if col in df.columns:
                # 基础时间特征
                df[f'{col}_year'] = df[col].dt.year
                df[f'{col}_month'] = df[col].dt.month
                df[f'{col}_day'] = df[col].dt.day
                df[f'{col}_hour'] = df[col].dt.hour
                df[f'{col}_dayofweek'] = df[col].dt.dayofweek  # 周几(0=周一)
                df[f'{col}_is_weekend'] = (df[col].dt.dayofweek >= 5).astype(int)  # 是否周末

                # 周期性特征(使用sin/cos编码月份)
                df[f'{col}_month_sin'] = np.sin(2 * np.pi * df[col].dt.month / 12)
                df[f'{col}_month_cos'] = np.cos(2 * np.pi * df[col].dt.month / 12)

        # 衍生时间特征
        if 'registerTime' in df.columns and 'lastLoginTime' in df.columns:
            # 账户年龄(天数)
            df['account_age_days'] = (df['lastLoginTime'] - df['registerTime']).dt.total_seconds() / (24 * 3600)

            # 最后登录距今天数(活跃度指标)
            current_time = pd.Timestamp.now()
            df['days_since_last_login'] = (current_time - df['lastLoginTime']).dt.total_seconds() / (24 * 3600)

            # 账户年龄分段
            df['account_age_months'] = df['account_age_days'] / 30

        return df

    def _create_interaction_features(self, df):
        """创建交叉特征"""
        df = df.copy()

        # 信贷相关比例特征
        if 'loanAmount' in df.columns and 'creditLimit' in df.columns:
            # 避免除以0
            df['loan_to_credit_ratio'] = df['loanAmount'] / (df['creditLimit'] + 1)

        # 贷款表现特征
        if 'overdueLoanCount' in df.columns and 'successfulLoans' in df.columns:
            df['overdue_rate'] = df['overdueLoanCount'] / (df['successfulLoans'] + 1)

        if 'normalLoanCount' in df.columns and 'successfulLoans' in df.columns:
            df['normal_loan_rate'] = df['normalLoanCount'] / (df['successfulLoans'] + 1)

        # 活跃度特征
        if 'workOrderCount' in df.columns and 'account_age_days' in df.columns:
            df['work_order_per_day'] = df['workOrderCount'] / (df['account_age_days'] + 1)

        if 'recentChatCount' in df.columns and 'days_since_last_login' in df.columns:
            df['chat_activity'] = df['recentChatCount'] / (df['days_since_last_login'] + 1)

        return df

    def _encode_features(self, df, is_training=True):
        """使用OneHotEncoder进行类别编码"""
        df = df.copy()

        if is_training:
            # 训练时:创建并拟合编码器
            self.onehot_encoder = OneHotEncoder(
                drop='first',  # 删除第一个类别避免多重共线性
                sparse_output=False,
                handle_unknown='ignore'  # 预测时遇到未知类别返回全0
            )

            # 拟合并转换
            encoded_features = self.onehot_encoder.fit_transform(df[self.categorical_features])
            encoded_feature_names = self.onehot_encoder.get_feature_names_out(self.categorical_features)

        else:
            # 预测时:使用已训练的编码器
            encoded_features = self.onehot_encoder.transform(df[self.categorical_features])
            encoded_feature_names = self.onehot_encoder.get_feature_names_out(self.categorical_features)

        # 创建编码后的DataFrame
        encoded_df = pd.DataFrame(
            encoded_features,
            columns=encoded_feature_names,
            index=df.index
        )

        # 删除原始类别特征,添加编码后的特征
        df = df.drop(columns=self.categorical_features)
        df = pd.concat([df, encoded_df], axis=1)

        # 转换布尔特征为整数
        for col in self.boolean_features:
            if col in df.columns:
                df[col] = df[col].astype(int)

        return df

    def _scale_features(self, df, is_training=True):
        """标准化数值特征"""
        df = df.copy()

        # 收集所有需要标准化的数值列
        numeric_cols = []

        # 原始数值特征
        numeric_cols.extend([col for col in self.numerical_features if col in df.columns])

        # 时间衍生特征
        time_derived_cols = [col for col in df.columns if any(
            time_col in col for time_col in self.datetime_features
        ) and col.endswith(('_year', '_month', '_day', '_hour', '_dayofweek', '_month_sin', '_month_cos'))]
        numeric_cols.extend(time_derived_cols)

        # 账户特征
        account_cols = ['account_age_days', 'days_since_last_login', 'account_age_months']
        numeric_cols.extend([col for col in account_cols if col in df.columns])

        # 交叉特征
        interaction_cols = ['loan_to_credit_ratio', 'overdue_rate', 'normal_loan_rate',
                           'work_order_per_day', 'chat_activity']
        numeric_cols.extend([col for col in interaction_cols if col in df.columns])

        # 去重
        numeric_cols = list(set(numeric_cols))

        if is_training:
            df[numeric_cols] = self.standard_scaler.fit_transform(df[numeric_cols])
        else:
            df[numeric_cols] = self.standard_scaler.transform(df[numeric_cols])

        return df

    def prepare_features(self, df, is_training=True):
        """完整的特征准备流程"""
        # 数据验证(仅在训练时)
        if is_training:
            validator = DataValidator()

            # 验证数值范围
            range_errors = validator.validate_numerical_ranges(df)
            if range_errors:
                print("警告 - 数值范围问题:")
                for error in range_errors:
                    print(f"  - {error}")

            # 验证逻辑一致性
            logic_errors = validator.validate_logical_consistency(df)
            if logic_errors:
                print("警告 - 逻辑一致性问题:")
                for error in logic_errors:
                    print(f"  - {error}")

        # 如果是训练模式,只保留需要的列
        if is_training:
            required_columns = (self.numerical_features +
                              self.categorical_features +
                              self.boolean_features +
                              self.datetime_features +
                              ['label'])
            df = df[required_columns].copy()
        else:
            required_columns = (self.numerical_features +
                              self.categorical_features +
                              self.boolean_features +
                              self.datetime_features)
            df = df[required_columns].copy()

        # 特征工程流程
        df = self._handle_missing_values(df, is_training)
        df = self._extract_datetime_features(df)
        df = self._create_interaction_features(df)
        df = self._encode_features(df, is_training)
        df = self._scale_features(df, is_training)

        # 移除原始时间列(已经提取了特征)
        datetime_cols_to_drop = [col for col in self.datetime_features if col in df.columns]
        df = df.drop(columns=datetime_cols_to_drop, errors='ignore')

        # 移除label列(如果存在)
        if 'label' in df.columns:
            df = df.drop(columns=['label'])

        return df

    def train(self, X, y):
        """训练模型"""
        self.model.fit(X, y)

    def predict(self, X):
        """预测"""
        if X is None or len(X) == 0:
            raise ValueError("输入数据为空")

        if not hasattr(self.model, 'classes_'):
            raise ValueError("模型尚未训练")

        return self.model.predict(X)

    def predict_proba(self, X):
        """预测概率"""
        if X is None or len(X) == 0:
            raise ValueError("输入数据为空")

        if not hasattr(self.model, 'classes_'):
            raise ValueError("模型尚未训练")

        return self.model.predict_proba(X)

    def get_feature_importance(self, feature_names, top_n=20):
        """获取特征重要性"""
        if not hasattr(self.model, 'feature_importances_'):
            raise ValueError("模型尚未训练或不支持特征重要性")

        importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)

        return importance_df.head(top_n)

    def save_model(self, model_path='model.joblib'):
        """保存模型和所有预处理器"""
        joblib.dump({
            'model': self.model,
            'onehot_encoder': self.onehot_encoder,
            'standard_scaler': self.standard_scaler,
            'numerical_medians': self.numerical_medians,
            'categorical_modes': self.categorical_modes
        }, model_path)

    def load_model(self, model_path='model.joblib'):
        """加载模型和所有预处理器"""
        model_data = joblib.load(model_path)
        self.model = model_data['model']
        self.onehot_encoder = model_data['onehot_encoder']
        self.standard_scaler = model_data['standard_scaler']
        self.numerical_medians = model_data.get('numerical_medians', {})
        self.categorical_modes = model_data.get('categorical_modes', {})
