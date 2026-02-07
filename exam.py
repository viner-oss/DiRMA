import numpy as np


def calculate_metrics(cm):
    """
    输入: 混淆矩阵 (numpy array)
    输出: 打印 Mean Acc, Mean Sens, Mean Spec 以及每一类的详细指标
    """
    # 1. 总体准确率 (Overall Accuracy)
    total_samples = np.sum(cm)
    true_positives_total = np.trace(cm)
    overall_acc = true_positives_total / total_samples

    # 2. 计算每一类的 Sensitivity 和 Specificity
    sensitivities = []
    specificities = []
    num_classes = cm.shape[0]

    print(f"{'Class':<6} | {'Sens':<10} | {'Spec':<10}")
    print("-" * 30)

    for i in range(num_classes):
        # TP: 对角线元素
        tp = cm[i, i]

        # FN: 这一行的和 - TP (这一行本来是i，但被预测成别的了)
        fn = np.sum(cm[i, :]) - tp

        # FP: 这一列的和 - TP (这一列被预测成i，但本来不是i)
        fp = np.sum(cm[:, i]) - tp

        # TN: 总数 - (这一行 + 这一列 - TP) (既不是i，也没被预测成i)
        tn = total_samples - (np.sum(cm[i, :]) + np.sum(cm[:, i]) - tp)

        # Sensitivity (Recall) = TP / (TP + FN)
        sens = tp / (tp + fn) if (tp + fn) > 0 else 0

        # Specificity = TN / (TN + FP)
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0

        sensitivities.append(sens)
        specificities.append(spec)

        print(f"{i:<6} | {sens:<10.4f} | {spec:<10.4f}")

    # 3. 计算平均值 (Macro-Average)
    mean_sens = np.mean(sensitivities)
    mean_spec = np.mean(specificities)

    print("-" * 30)
    print(f"Overall Accuracy : {overall_acc:.4f}")
    print(f"Mean Sensitivity : {mean_sens:.4f}")
    print(f"Mean Specificity : {mean_spec:.4f}")


# --- 你的数据 ---
cm = np.array([[1, 1, 0], [0, 2, 2], [0, 1, 6]])

calculate_metrics(cm)