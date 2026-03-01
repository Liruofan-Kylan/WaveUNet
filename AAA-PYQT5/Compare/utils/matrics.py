import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
# from utils.reference_code.medpy_binary import __surface_distances

# 计算平均值，训练中计算损失值或其他指标的平均值
class AverageMeter(object):
    def __init__(self):
        self.val = 0#当前值
        self.avg = 0#平均值
        self.sum = 0#当前所有值的总和
        self.count = 0#累计的数量

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

    def average(self):
        return self.avg

# 计算预测标签与真实标签之间的交集、并集、预测面积和标签面积
# 输入：
# pred_label: 预测标签。
# label: 真实标签。
# num_classes: 类别数。
# ignore_index: 需要忽略的标签索引（如背景等）。
# 输出：返回交集、并集、预测区域和标签区域的面积。
def intersect_and_union(pred_label, label, num_classes, ignore_index=None):
    if ignore_index is not None:
        mask = (label != ignore_index)
        pred_label = pred_label[mask]
        label = label[mask]

    intersect = pred_label[pred_label == label]
    area_intersect, _ = np.histogram(intersect, bins=np.arange(num_classes + 1))
    area_pred, _ = np.histogram(pred_label, bins=np.arange(num_classes + 1))
    area_label, _ = np.histogram(label, bins=np.arange(num_classes + 1))
    area_union = area_pred + area_label - area_intersect
    return area_intersect, area_union, area_pred, area_label

# 计算预测结果与真实结果之间的 Hausdorff 距离（HD）。HD 用于衡量预测边界与真实边界的最大距离。
# 输入：
# result: 预测分割结果。
# reference: 真实分割结果。
# voxelspacing: 体素间距（可选）。
# connectivity: 连通性（可选）。
# 输出：返回最大 Hausdorff 距离。
# def hd(result, reference, voxelspacing=None, connectivity=1):
#     if np.sum(result) == 0:   # {foreground pixel}=∅, hd=inf
#         return -1
#
#     hd1 = __surface_distances(result, reference, voxelspacing, connectivity).max()
#     hd2 = __surface_distances(reference, result, voxelspacing, connectivity).max()
#     hd = max(hd1, hd2)
#     return hd

# 计算分割的各种评价指标。
class SegMetric():
    def __init__(self, n_class, index=(1,)):
        self.dice = None
        self.iou = None
        self.acc = None
        self.hd = None
        self.n_class = n_class
        self.index = index

    def fit(self, pred, target, EPS=1e-8, calculate_all=False):
        try:
            assert len(pred.shape) == len(target.shape) == 2
        except:
            print(pred.shape, target.shape)

        area_inter, area_union, area_pred, area_target = intersect_and_union(pred, target, self.n_class, None)
        _dice = 2 * np.take(area_inter, self.index) / (np.take(area_target, self.index) + np.take(area_pred, self.index) + EPS)
        self.dice = np.mean(_dice)

        # if calculate_all:
            # _acc = np.take(area_inter, self.index) / (np.take(area_target, self.index) + EPS)
            # _iou = np.take(area_inter, self.index) / (np.take(area_union, self.index) + EPS)
            # self.acc = np.mean(_acc)
            # self.iou = np.mean(_iou)
            # self.hd = hd(pred, target)

# 计算每个图像的指标，主要是 Dice 系数。如果是训练阶段，只计算 Dice 系数；否则，还会计算 Hausdorff 距离等指标。
# 输入：
# logits: 模型预测的原始输出。
# target: 真实标签。
# is_train: 是否处于训练阶段。
# dice_per_class: 是否按类别计算 Dice 系数。
# 输出：返回每个类别的指标（如背景、前景）。
def binary_metric_per_image(logits, target, is_train=True, dice_per_class=False):   # numpy
    predict = np.argmax(logits, axis=0)
    metric1, metric2, metric3 = None, None, None

    metric3 = SegMetric(n_class=2, index=(0, 1))  # background & foreground
    if is_train:
        metric3.fit(predict, target)   # calculate dice only
    else:
        metric3.fit(predict, target, calculate_all=True)   # calculate all metrics

    if dice_per_class:
        metric1 = SegMetric(n_class=2, index=(0,))  # background
        metric1.fit(predict, target)

        metric2 = SegMetric(n_class=2, index=(1,))  # foreground
        metric2.fit(predict, target)

    return metric1, metric2, metric3

# 用于计算混淆矩阵，进而计算不同的评估指标，如 Dice 系数、TP、FP、TN 和 FN
class ConfusionMatrix:
    def __init__(self, test=None, reference=None):
        self.tp = None
        self.fp = None
        self.tn = None
        self.fn = None
        self.reference = reference
        self.test = test

    # 计算 TP、FP、TN 和 FN
    def compute(self):
        assert self.test.shape == self.reference.shape, "Shape mismatch: {} and {}".format(self.test.shape, self.reference.shape)
        self.tp = int(((self.test != 0) * (self.reference != 0)).sum())
        self.fp = int(((self.test != 0) * (self.reference == 0)).sum())
        self.tn = int(((self.test == 0) * (self.reference == 0)).sum())
        self.fn = int(((self.test == 0) * (self.reference != 0)).sum())

    # 获取混淆矩阵的各个元素
    def get_matrix(self):
        for entry in (self.tp, self.fp, self.tn, self.fn):
            if entry is None:
                self.compute()
                break
        return self.tp, self.fp, self.tn, self.fn

# 计算每个类别的 Dice 系数。
# 输入：
# test: 预测图像，通常为 one-hot 编码形式。
# reference: 真实标签，同样为 one-hot 编码形式。
# eps: 避免除以零的小常数。
# 输出：返回每个类别的 Dice 系数
def dice_per_image(test=None, reference=None, eps=1e-7):   # test: [2,H,W]   reference: [2,H,W]
    """2TP / (2TP + FP + FN)"""

    test_dice = []
    for i in range(test.shape[0]):   # each class in one-hot
        confusion_matrix = ConfusionMatrix(test[i], reference[i])
        tp, fp, tn, fn = confusion_matrix.get_matrix()
        dc = float((2 * tp) / (2 * tp + fp + fn + eps))
        test_dice.append(dc)
    return np.array(test_dice)

# 计算每个类别的 True Positive Rate (TPR) 和 False Positive Rate (FPR)。
# 输入：
# test: 预测图像。
# reference: 真实标签。
# eps: 避免除以零的小常数。
# 输出：返回每个类别的 TPR 和 FPR。
def tpr_fpr_per_image(test=None, reference=None, eps=1e-7):   # test: [2,H,W]   reference: [2,H,W]
    tpr, fpr = [], []
    for i in range(test.shape[0]):  # each class in one-hot
        confusion_matrix = ConfusionMatrix(test[i], reference[i])
        tp, fp, tn, fn = confusion_matrix.get_matrix()
        TPR = float(tp / (tp + fn + eps))
        FPR = float(fp / (fp + tn + eps))
        tpr.append(np.round(TPR, 4))
        fpr.append(np.round(FPR, 4))
    return np.array(tpr), np.array(fpr)

# 将标签转换为 one-hot 编码形式。
# 输入：
# label: 输入的标签，通常是二维的。
# n_classes: 类别数量。
# 输出：返回 one-hot 编码后的标签。
def onehot_encoding(label, n_classes=2):   # label: numpy
    label = torch.tensor(label)
    label = label.long()
    B, H, W = label.shape
    one_hot = torch.zeros(B, n_classes, H, W, device=label.device)
    one_hot.scatter_(1, label.unsqueeze(1), 1)
    return one_hot.cpu().detach().numpy()