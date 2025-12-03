import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold, GridSearchCV
from sklearn.metrics import (confusion_matrix, classification_report, f1_score,
                            roc_auc_score, accuracy_score, precision_recall_fscore_support)
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier
import seaborn as sns
import matplotlib.pyplot as plt
from model import UserClassificationModel
from collections import Counter
import logging
import warnings
import json
import time
from datetime import datetime

warnings.filterwarnings('ignore')
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ModelComparator:
    """多模型对比器"""

    def __init__(self):
        self.models = {}
        self.results = {}
        self.training_times = {}

    def add_model(self, name, model, param_grid=None):
        """添加模型到对比列表"""
        self.models[name] = {
            'model': model,
            'param_grid': param_grid
        }

    def train_all(self, X_train, y_train, X_test, y_test, use_tuning=True):
        """训练所有模型"""
        for name, model_info in self.models.items():
            logger.info("\n" + "=" * 80)
            logger.info(f"训练模型: {name}")
            logger.info("=" * 80)

            start_time = time.time()

            if use_tuning and model_info['param_grid']:
                # 超参数调优
                logger.info(f"执行超参数调优...")
                cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

                grid_search = GridSearchCV(
                    model_info['model'],
                    model_info['param_grid'],
                    cv=cv,
                    scoring='f1_weighted',
                    n_jobs=-1,
                    verbose=1
                )

                grid_search.fit(X_train, y_train)
                best_model = grid_search.best_estimator_

                logger.info(f"最佳参数: {grid_search.best_params_}")
                logger.info(f"最佳CV F1分数: {grid_search.best_score_:.4f}")
            else:
                # 直接训练
                best_model = model_info['model']
                best_model.fit(X_train, y_train)

            training_time = time.time() - start_time
            self.training_times[name] = training_time

            # 评估
            self.results[name] = self._evaluate_model(
                name, best_model, X_train, y_train, X_test, y_test
            )

            logger.info(f"训练时间: {training_time:.2f}秒")

    def _evaluate_model(self, name, model, X_train, y_train, X_test, y_test):
        """评估单个模型"""
        # 训练集预测
        y_train_pred = model.predict(X_train)
        train_accuracy = accuracy_score(y_train, y_train_pred)

        # 测试集预测
        y_test_pred = model.predict(X_test)
        test_accuracy = accuracy_score(y_test, y_test_pred)

        # F1分数
        f1_weighted = f1_score(y_test, y_test_pred, average='weighted')
        f1_macro = f1_score(y_test, y_test_pred, average='macro')

        # 预测概率
        if hasattr(model, 'predict_proba'):
            y_test_proba = model.predict_proba(X_test)
            try:
                auc_score = roc_auc_score(y_test, y_test_proba, multi_class='ovr', average='weighted')
            except:
                auc_score = None
        else:
            y_test_proba = None
            auc_score = None

        # 每个类别的指标
        precision, recall, f1, support = precision_recall_fscore_support(
            y_test, y_test_pred, average=None
        )

        results = {
            'model': model,
            'train_accuracy': train_accuracy,
            'test_accuracy': test_accuracy,
            'f1_weighted': f1_weighted,
            'f1_macro': f1_macro,
            'auc_score': auc_score,
            'y_test_pred': y_test_pred,
            'y_test_proba': y_test_proba,
            'per_class_metrics': {
                'precision': precision,
                'recall': recall,
                'f1': f1,
                'support': support
            }
        }

        logger.info(f"训练集准确率: {train_accuracy:.4f}")
        logger.info(f"测试集准确率: {test_accuracy:.4f}")
        logger.info(f"F1-weighted: {f1_weighted:.4f}")
        logger.info(f"F1-macro: {f1_macro:.4f}")
        if auc_score:
            logger.info(f"AUC-ROC: {auc_score:.4f}")

        return results

    def get_comparison_table(self):
        """生成对比表格"""
        data = []
        for name, result in self.results.items():
            data.append({
                'Model': name,
                'Train Acc': f"{result['train_accuracy']:.4f}",
                'Test Acc': f"{result['test_accuracy']:.4f}",
                'F1-Weighted': f"{result['f1_weighted']:.4f}",
                'F1-Macro': f"{result['f1_macro']:.4f}",
                'AUC-ROC': f"{result['auc_score']:.4f}" if result['auc_score'] else 'N/A',
                'Train Time (s)': f"{self.training_times[name]:.2f}"
            })

        return pd.DataFrame(data)

    def plot_comparison(self, save_path='model_comparison.png'):
        """绘制模型对比图"""
        comparison_df = self.get_comparison_table()

        # 提取数值
        models = comparison_df['Model'].values
        metrics = {
            'Test Acc': [float(v) for v in comparison_df['Test Acc']],
            'F1-Weighted': [float(v) for v in comparison_df['F1-Weighted']],
            'F1-Macro': [float(v) for v in comparison_df['F1-Macro']]
        }

        # 绘图
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))

        for idx, (metric_name, values) in enumerate(metrics.items()):
            ax = axes[idx]
            bars = ax.bar(range(len(models)), values, color='steelblue', alpha=0.8)
            ax.set_xticks(range(len(models)))
            ax.set_xticklabels(models, rotation=45, ha='right')
            ax.set_ylabel(metric_name)
            ax.set_title(f'{metric_name} Comparison')
            ax.set_ylim([0, 1])
            ax.grid(axis='y', alpha=0.3)

            # 在柱子上显示数值
            for i, (bar, val) in enumerate(zip(bars, values)):
                ax.text(bar.get_x() + bar.get_width()/2, val + 0.02,
                       f'{val:.3f}', ha='center', va='bottom', fontsize=9)

        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        logger.info(f"模型对比图已保存到: {save_path}")

    def get_best_model(self, metric='f1_weighted'):
        """获取最佳模型"""
        best_name = max(self.results.keys(), key=lambda x: self.results[x][metric])
        return best_name, self.results[best_name]['model']


def plot_confusion_matrix(y_true, y_pred, model_name, labels=None, save_path='confusion_matrix.png'):
    """绘制混淆矩阵"""
    plt.figure(figsize=(10, 8))
    cm = confusion_matrix(y_true, y_pred)

    # 计算百分比
    cm_percent = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

    # 创建热力图
    sns.heatmap(cm_percent,
                annot=True,
                fmt='.2%',
                cmap='Blues',
                xticklabels=labels if labels else True,
                yticklabels=labels if labels else True)

    plt.title(f'Confusion Matrix - {model_name}')
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')

    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    logger.info(f"混淆矩阵已保存到: {save_path}")


def plot_feature_importance_comparison(models_dict, feature_names, top_n=20,
                                      save_path='feature_importance_comparison.png'):
    """对比不同模型的特征重要性"""
    fig, axes = plt.subplots(2, 3, figsize=(20, 12))
    axes = axes.flatten()

    for idx, (name, result) in enumerate(models_dict.items()):
        if idx >= len(axes):
            break

        model = result['model']

        # 获取特征重要性
        if hasattr(model, 'feature_importances_'):
            importance = model.feature_importances_
        elif hasattr(model, 'coef_'):
            importance = np.abs(model.coef_).mean(axis=0)
        else:
            continue

        # 创建DataFrame并排序
        importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': importance
        }).sort_values('importance', ascending=False).head(top_n)

        # 绘制
        ax = axes[idx]
        ax.barh(range(len(importance_df)), importance_df['importance'])
        ax.set_yticks(range(len(importance_df)))
        ax.set_yticklabels(importance_df['feature'], fontsize=8)
        ax.set_xlabel('Importance')
        ax.set_title(f'{name} - Top {top_n} Features')
        ax.invert_yaxis()

    # 隐藏多余的子图
    for idx in range(len(models_dict), len(axes)):
        axes[idx].axis('off')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    logger.info(f"特征重要性对比图已保存到: {save_path}")


def train_models_comparison(use_tuning=False):
    """训练和对比多个模型"""
    try:
        # 1. 加载数据
        logger.info("=" * 80)
        logger.info("加载数据")
        logger.info("=" * 80)
        df = pd.read_csv('labeled_user_data_en.csv')
        logger.info(f"数据集大小: {df.shape}")

        # 移除不需要的列
        for col in ['primaryCategory', 'secondaryCategory', 'idCardAddress']:
            if col in df.columns:
                df = df.drop(col, axis=1)

        # 2. 特征工程
        logger.info("\n" + "=" * 80)
        logger.info("特征工程")
        logger.info("=" * 80)
        model_processor = UserClassificationModel()

        X = model_processor.prepare_features(df, is_training=True)
        y = df['label']

        logger.info(f"特征数量: {X.shape[1]}")
        logger.info(f"样本数量: {len(X)}")

        # 3. 数据分割
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        logger.info(f"训练集: {X_train.shape}, 测试集: {X_test.shape}")

        # 4. 定义模型
        logger.info("\n" + "=" * 80)
        logger.info("初始化模型")
        logger.info("=" * 80)

        comparator = ModelComparator()

        # LightGBM (推荐 - 快速且准确)
        lgb_model = lgb.LGBMClassifier(
            random_state=42,
            n_jobs=-1,
            class_weight='balanced',
            verbose=-1
        )
        lgb_params = {
            'n_estimators': [100, 200, 300],
            'max_depth': [5, 10, 15],
            'learning_rate': [0.01, 0.05, 0.1],
            'num_leaves': [31, 50, 70],
            'min_child_samples': [10, 20, 30]
        } if use_tuning else None
        comparator.add_model('LightGBM', lgb_model, lgb_params)

        # XGBoost (强大但较慢)
        xgb_model = xgb.XGBClassifier(
            random_state=42,
            n_jobs=-1,
            eval_metric='mlogloss',
            verbosity=0
        )
        xgb_params = {
            'n_estimators': [100, 200, 300],
            'max_depth': [3, 5, 7],
            'learning_rate': [0.01, 0.05, 0.1],
            'subsample': [0.8, 0.9, 1.0],
            'colsample_bytree': [0.8, 0.9, 1.0]
        } if use_tuning else None
        comparator.add_model('XGBoost', xgb_model, xgb_params)

        # CatBoost (自动处理类别特征)
        catboost_model = CatBoostClassifier(
            random_state=42,
            verbose=0,
            class_weights='Balanced'
        )
        catboost_params = {
            'iterations': [100, 200, 300],
            'depth': [4, 6, 8],
            'learning_rate': [0.03, 0.1, 0.3]
        } if use_tuning else None
        comparator.add_model('CatBoost', catboost_model, catboost_params)

        # Random Forest (基线模型)
        rf_model = RandomForestClassifier(
            random_state=42,
            n_jobs=-1,
            class_weight='balanced'
        )
        rf_params = {
            'n_estimators': [100, 200, 300],
            'max_depth': [10, 20, None],
            'min_samples_split': [2, 5, 10]
        } if use_tuning else None
        comparator.add_model('RandomForest', rf_model, rf_params)

        # Gradient Boosting (sklearn基础实现)
        gb_model = GradientBoostingClassifier(
            random_state=42
        )
        gb_params = {
            'n_estimators': [100, 200],
            'max_depth': [3, 5, 7],
            'learning_rate': [0.01, 0.1]
        } if use_tuning else None
        comparator.add_model('GradientBoosting', gb_model, gb_params)

        # 5. 训练所有模型
        logger.info("\n" + "=" * 80)
        logger.info(f"开始训练所有模型 (超参数调优: {use_tuning})")
        logger.info("=" * 80)

        comparator.train_all(X_train, y_train, X_test, y_test, use_tuning=use_tuning)

        # 6. 输出对比结果
        logger.info("\n" + "=" * 80)
        logger.info("模型对比结果")
        logger.info("=" * 80)

        comparison_table = comparator.get_comparison_table()
        logger.info(f"\n{comparison_table.to_string(index=False)}")

        # 保存对比表格
        comparison_table.to_csv('model_comparison.csv', index=False)
        logger.info("\n对比表格已保存到: model_comparison.csv")

        # 7. 绘制对比图
        comparator.plot_comparison('model_comparison.png')

        # 8. 获取最佳模型
        best_name, best_model = comparator.get_best_model('f1_weighted')
        logger.info("\n" + "=" * 80)
        logger.info(f"最佳模型: {best_name}")
        logger.info("=" * 80)
        logger.info(f"F1-weighted: {comparator.results[best_name]['f1_weighted']:.4f}")
        logger.info(f"F1-macro: {comparator.results[best_name]['f1_macro']:.4f}")
        logger.info(f"AUC-ROC: {comparator.results[best_name]['auc_score']:.4f}")

        # 9. 保存最佳模型的混淆矩阵
        unique_labels = sorted(list(set(y_test) | set(y_train)))
        label_names = [f"Class {label}" for label in unique_labels]

        plot_confusion_matrix(
            y_test,
            comparator.results[best_name]['y_test_pred'],
            best_name,
            label_names,
            f'confusion_matrix_{best_name.lower()}.png'
        )

        # 10. 特征重要性对比
        logger.info("\n" + "=" * 80)
        logger.info("特征重要性分析")
        logger.info("=" * 80)

        plot_feature_importance_comparison(
            comparator.results,
            X.columns,
            top_n=15
        )

        # 输出最佳模型的Top特征
        if hasattr(best_model, 'feature_importances_'):
            importance_df = pd.DataFrame({
                'feature': X.columns,
                'importance': best_model.feature_importances_
            }).sort_values('importance', ascending=False).head(20)

            logger.info(f"\n{best_name} - Top 20 重要特征:")
            logger.info(f"\n{importance_df.to_string(index=False)}")

        # 11. 保存最佳模型
        logger.info("\n" + "=" * 80)
        logger.info("保存最佳模型")
        logger.info("=" * 80)

        # 更新模型处理器的分类器为最佳模型
        model_processor.model = best_model
        model_processor.save_model(f'model_best_{best_name.lower()}.joblib')
        logger.info(f"最佳模型已保存到: model_best_{best_name.lower()}.joblib")

        # 同时保存为默认模型
        model_processor.save_model('model.joblib')
        logger.info("最佳模型已保存为: model.joblib")

        # 12. 生成详细报告
        logger.info("\n" + "=" * 80)
        logger.info("详细分类报告 - " + best_name)
        logger.info("=" * 80)

        report = classification_report(
            y_test,
            comparator.results[best_name]['y_test_pred'],
            target_names=label_names
        )
        logger.info(f"\n{report}")

        # 13. 保存完整结果到JSON
        results_summary = {
            'timestamp': datetime.now().isoformat(),
            'best_model': best_name,
            'models': {}
        }

        for name, result in comparator.results.items():
            results_summary['models'][name] = {
                'train_accuracy': float(result['train_accuracy']),
                'test_accuracy': float(result['test_accuracy']),
                'f1_weighted': float(result['f1_weighted']),
                'f1_macro': float(result['f1_macro']),
                'auc_score': float(result['auc_score']) if result['auc_score'] else None,
                'training_time': float(comparator.training_times[name])
            }

        with open('model_results.json', 'w') as f:
            json.dump(results_summary, f, indent=2)
        logger.info("\n完整结果已保存到: model_results.json")

        logger.info("\n" + "=" * 80)
        logger.info("训练完成!")
        logger.info("=" * 80)

        return comparator, best_model, best_name

    except Exception as e:
        logger.error(f"训练过程出错: {str(e)}")
        import traceback
        logger.error(traceback.format_exc())
        raise


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='训练和对比多个分类模型')
    parser.add_argument('--tuning', action='store_true',
                       help='启用超参数调优(需要较长时间)')
    args = parser.parse_args()

    train_models_comparison(use_tuning=args.tuning)
