import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold, GridSearchCV
from sklearn.metrics import confusion_matrix, classification_report, f1_score, roc_auc_score
from sklearn.metrics import precision_recall_fscore_support
import seaborn as sns
import matplotlib.pyplot as plt
from model import UserClassificationModel
from collections import Counter
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def plot_confusion_matrix(y_true, y_pred, labels=None, save_path='confusion_matrix.png'):
    """绘制混淆矩阵并保存为图片"""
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

    plt.title('Confusion Matrix')
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')

    # 保存图片
    plt.savefig(save_path)
    plt.close()
    logger.info(f"Confusion matrix saved to {save_path}")


def plot_class_distribution(y, title='Class Distribution', save_path='class_distribution.png'):
    """绘制类别分布图"""
    plt.figure(figsize=(10, 6))

    class_counts = Counter(y)
    classes = sorted(class_counts.keys())
    counts = [class_counts[c] for c in classes]

    plt.bar(classes, counts, color='steelblue')
    plt.xlabel('Class Label')
    plt.ylabel('Count')
    plt.title(title)

    # 在柱状图上显示数量
    for i, (cls, count) in enumerate(zip(classes, counts)):
        plt.text(cls, count + max(counts) * 0.01, str(count), ha='center')

    plt.savefig(save_path)
    plt.close()
    logger.info(f"Class distribution saved to {save_path}")


def plot_feature_importance(model, feature_names, top_n=20, save_path='feature_importance.png'):
    """绘制特征重要性图"""
    importance_df = model.get_feature_importance(feature_names, top_n=top_n)

    plt.figure(figsize=(12, 8))
    plt.barh(range(len(importance_df)), importance_df['importance'])
    plt.yticks(range(len(importance_df)), importance_df['feature'])
    plt.xlabel('Importance')
    plt.title(f'Top {top_n} Feature Importances')
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    logger.info(f"Feature importance saved to {save_path}")


def evaluate_model_comprehensive(model, X_test, y_test, unique_labels):
    """综合评估模型"""
    logger.info("\n" + "=" * 80)
    logger.info("模型综合评估")
    logger.info("=" * 80)

    # 预测
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)

    # 1. 整体准确率
    accuracy = (y_pred == y_test).mean()
    logger.info(f"\n整体准确率: {accuracy:.4f}")

    # 2. 加权F1分数(考虑类别不平衡)
    weighted_f1 = f1_score(y_test, y_pred, average='weighted')
    macro_f1 = f1_score(y_test, y_pred, average='macro')
    logger.info(f"加权F1分数: {weighted_f1:.4f}")
    logger.info(f"宏平均F1分数: {macro_f1:.4f}")

    # 3. 每个类别的详细指标
    logger.info("\n分类报告:")
    report = classification_report(y_test, y_pred, target_names=[f"Class {i}" for i in unique_labels])
    logger.info(f"\n{report}")

    # 4. 每个类别的准确率
    logger.info("\n每类别准确率:")
    cm = confusion_matrix(y_test, y_pred)
    per_class_accuracy = cm.diagonal() / cm.sum(axis=1)
    for label, acc in zip(unique_labels, per_class_accuracy):
        logger.info(f"  Class {label}: {acc:.4f}")

    # 5. AUC (多分类使用 ovr - one-vs-rest)
    try:
        auc_ovr = roc_auc_score(y_test, y_pred_proba, multi_class='ovr', average='weighted')
        logger.info(f"\nAUC-ROC (weighted): {auc_ovr:.4f}")
    except Exception as e:
        logger.warning(f"无法计算AUC: {e}")

    return {
        'accuracy': accuracy,
        'weighted_f1': weighted_f1,
        'macro_f1': macro_f1,
        'y_pred': y_pred,
        'y_pred_proba': y_pred_proba
    }


def perform_hyperparameter_tuning(X_train, y_train):
    """执行超参数调优"""
    logger.info("\n" + "=" * 80)
    logger.info("开始超参数调优 (使用GridSearchCV)")
    logger.info("=" * 80)

    # 创建基础模型
    from sklearn.ensemble import RandomForestClassifier

    base_model = RandomForestClassifier(
        random_state=42,
        n_jobs=-1,
        class_weight='balanced'
    )

    # 定义参数网格
    param_grid = {
        'n_estimators': [100, 200, 300],
        'max_depth': [10, 20, None],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4],
        'max_features': ['sqrt', 'log2']
    }

    # 使用分层K折交叉验证
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # GridSearchCV
    grid_search = GridSearchCV(
        base_model,
        param_grid,
        cv=cv,
        scoring='f1_weighted',  # 使用加权F1作为优化目标
        n_jobs=-1,
        verbose=2
    )

    logger.info("开始网格搜索...")
    grid_search.fit(X_train, y_train)

    logger.info("\n最佳参数:")
    for param, value in grid_search.best_params_.items():
        logger.info(f"  {param}: {value}")

    logger.info(f"\n最佳交叉验证F1分数: {grid_search.best_score_:.4f}")

    return grid_search.best_estimator_, grid_search.best_params_


def train_model_with_cv(use_tuning=True):
    """训练模型(支持交叉验证和超参数调优)"""
    try:
        # 1. 加载数据
        logger.info("=" * 80)
        logger.info("加载数据")
        logger.info("=" * 80)
        df = pd.read_csv('labeled_user_data_en.csv')
        logger.info(f"数据集大小: {df.shape}")

        # 移除不需要的列
        if 'primaryCategory' in df.columns:
            df = df.drop('primaryCategory', axis=1)
        if 'secondaryCategory' in df.columns:
            df = df.drop('secondaryCategory', axis=1)
        if 'idCardAddress' in df.columns:
            df = df.drop('idCardAddress', axis=1)

        # 2. 分析类别分布
        logger.info("\n" + "=" * 80)
        logger.info("类别分布分析")
        logger.info("=" * 80)
        logger.info(f"\n{df['label'].value_counts().sort_index()}")
        logger.info(f"\n类别占比:\n{df['label'].value_counts(normalize=True).sort_index()}")

        # 绘制类别分布图
        plot_class_distribution(df['label'], save_path='class_distribution.png')

        # 3. 初始化模型并准备特征
        logger.info("\n" + "=" * 80)
        logger.info("特征工程")
        logger.info("=" * 80)
        model = UserClassificationModel()

        X = model.prepare_features(df, is_training=True)
        y = df['label']

        logger.info(f"特征数量: {X.shape[1]}")
        logger.info(f"特征列表: {list(X.columns)[:20]}...")  # 显示前20个特征

        # 4. 分割数据 (分层采样)
        logger.info("\n" + "=" * 80)
        logger.info("数据分割")
        logger.info("=" * 80)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y  # 使用分层采样
        )
        logger.info(f"训练集大小: {X_train.shape}")
        logger.info(f"测试集大小: {X_test.shape}")

        # 5. 训练模型
        if use_tuning:
            # 使用超参数调优
            best_model, best_params = perform_hyperparameter_tuning(X_train, y_train)
            # 更新模型的分类器
            model.model = best_model
        else:
            # 使用默认参数训练
            logger.info("\n" + "=" * 80)
            logger.info("训练模型 (使用默认参数)")
            logger.info("=" * 80)
            model.train(X_train, y_train)

        # 6. 交叉验证评估
        logger.info("\n" + "=" * 80)
        logger.info("交叉验证评估")
        logger.info("=" * 80)
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

        # 使用多个评分指标
        scoring_metrics = ['accuracy', 'f1_weighted', 'f1_macro']
        for metric in scoring_metrics:
            cv_scores = cross_val_score(model.model, X_train, y_train, cv=cv, scoring=metric, n_jobs=-1)
            logger.info(f"{metric}: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")

        # 7. 在测试集上评估
        unique_labels = sorted(list(set(y_test) | set(y_train)))
        eval_results = evaluate_model_comprehensive(model, X_test, y_test, unique_labels)

        # 8. 绘制混淆矩阵
        label_names = [f"Class {label}" for label in unique_labels]
        plot_confusion_matrix(y_test, eval_results['y_pred'], label_names)

        # 9. 特征重要性分析
        logger.info("\n" + "=" * 80)
        logger.info("特征重要性分析")
        logger.info("=" * 80)
        feature_importance = model.get_feature_importance(X.columns, top_n=20)
        logger.info(f"\n前20重要特征:\n{feature_importance}")

        # 绘制特征重要性图
        plot_feature_importance(model, X.columns, top_n=20)

        # 10. 保存模型
        logger.info("\n" + "=" * 80)
        logger.info("保存模型")
        logger.info("=" * 80)
        model.save_model('model.joblib')
        logger.info("模型已保存到 model.joblib")

        # 11. 输出最终总结
        logger.info("\n" + "=" * 80)
        logger.info("训练总结")
        logger.info("=" * 80)
        logger.info(f"测试集准确率: {eval_results['accuracy']:.4f}")
        logger.info(f"加权F1分数: {eval_results['weighted_f1']:.4f}")
        logger.info(f"宏平均F1分数: {eval_results['macro_f1']:.4f}")
        logger.info(f"特征数量: {X.shape[1]}")
        logger.info(f"训练样本数: {len(X_train)}")
        logger.info(f"测试样本数: {len(X_test)}")

        logger.info("\n训练完成!")

    except Exception as e:
        logger.error(f"训练过程中出现错误: {str(e)}")
        logger.error("错误详情:", exc_info=True)
        raise


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='训练用户分类模型')
    parser.add_argument('--no-tuning', action='store_true', help='不进行超参数调优')
    args = parser.parse_args()

    train_model_with_cv(use_tuning=not args.no_tuning)
