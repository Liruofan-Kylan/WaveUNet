import numpy as np
from torch.utils.data import DataLoader
import argparse
import os
from collections import OrderedDict
import pandas as pd
import torch
import torch.backends.cudnn as cudnn
import torch.optim as optim
import yaml
from torch.optim import lr_scheduler
from tqdm import tqdm
import random
import cv2
from visdom import Visdom

from utils.matrics import binary_metric_per_image

# 设置随机种子，以确保实验的可重复性
def set_seed(SEED=0):
    # PyTorch
    torch.manual_seed(SEED)
    torch.cuda.manual_seed(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.cuda.manual_seed(SEED)

    # Numpy
    np.random.seed(SEED)

    # Python's Random
    random.seed(SEED)

# 计算并更新图像分割任务的指标（如 Dice 系数），可以根据需要计算按类别（背景、前景）的 Dice 系数。
def cal_seg_metric(outputs, label,    # outputs: Tensor, label: Tensor
                   class_mean_dice, background_dice=None, foreground_dice=None,   # AverageMeter()
                   is_train=True, dice_per_class=False):
    outputs = outputs.cpu().detach().numpy()
    targets = label.cpu().detach().numpy()
    for o, l in zip(outputs, targets):
        metric1, metric2, metric3 = binary_metric_per_image(o, l, is_train, dice_per_class)
        if background_dice:
            background_dice.update(metric1.dice, label.shape[0])
        if foreground_dice:
            foreground_dice.update(metric2.dice, label.shape[0])
        class_mean_dice.update(metric3.dice, label.shape[0])

# 保存预测结果的图像，生成彩色的图像进行可视化，并可以选择两种方式表示 Ground Truth
# 创建保存预测图像的文件夹。
# logits.argmax(dim=1) 获取预测结果的最大值索引，通常是分割任务中每个像素所属的类别（0 或 1）。
# 使用 np.clip 将预测结果的像素值归一化到 [0, 255]。
# 将 mask 转换为 [0, 255] 范围的整数图像（0 为背景，255 为前景）。
def save_predict_map(logits, mask, filenames, folder, GT='color'):
    if not os.path.exists(folder):
        os.makedirs(folder, exist_ok=True)

    predict = logits.argmax(dim=1).cpu().numpy()  # (B, H, W)   像素值[0,1]
    predict = np.clip(predict * 255, 0, 255)  # 像素值[0,255]
    mask = (mask * 255).cpu().numpy()   # (B, H, W)   像素值0、255
    predict = np.uint8(predict)
    mask = np.uint8(mask)

    if GT == 'boundary':   # ground truth 用红色轮廓线进行表示
        for i in range(predict.shape[0]):
            pred = predict[i, :, :]
            pred = cv2.cvtColor(pred, cv2.COLOR_GRAY2BGR)
            m = mask[i, :, :]
            contours, _ = cv2.findContours(m, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
            for c in contours:
                cv2.drawContours(pred, [c], 0, (0, 0, 255), 3)
            cv2.imwrite(os.path.join(folder, filenames[i] + '.jpg'), pred)

    elif GT == 'color':   # true positive、false positive、false negative 用三种色块进行表示
        for i in range(predict.shape[0]):
            pred = predict[i, :, :]
            m = mask[i, :, :]

            tp = (pred != 0) & (m != 0)
            fp = (pred != 0) & (m == 0)
            fn = (pred == 0) & (m != 0)

            color_mask = np.zeros((pred.shape[0], pred.shape[1], 3), dtype=np.uint8)
            color_mask[tp] = [255, 255, 136]  # Yellow for correct predictions
            color_mask[fp] = [0, 128, 255]  # Orange for false negatives
            color_mask[fn] = [102, 255, 255]  # Blue for false positives
            cv2.imwrite(os.path.join(folder, filenames[i] + '.jpg'), color_mask)

# 计算测试集的指标（如 Dice 系数、Hausdorff 距离等）并打印出来。
# outs 和 labels 是预测输出和真实标签，分别形状为 (B, 2, H, W) 和 (B, H, W)。
# 遍历每个样本，使用 binary_metric_per_image 计算每个样本的 Dice 系数和 Hausdorff 距离等指标。
# 根据是否是训练阶段和是否需要按类别计算 Dice 系数，分别更新相关列表。
def cal_test_metrics(outs, labels, is_train=False, dice_per_class=True):   # outs: numpy.array, labels: numpy.array
    print(outs.shape, labels.shape)  # (218, 2, 256, 288)   (218, 256, 288)

    dice1, dice2, dice3 = [], [], []
    hd = []
    for o, l in zip(outs, labels):
        metric1, metric2, metric3 = binary_metric_per_image(o, l, is_train, dice_per_class)
        if dice_per_class:
            dice1.append(metric1.dice)
            dice2.append(metric2.dice)
        dice3.append(metric3.dice)
        if not is_train and metric3.hd > 0:
            hd.append(metric3.hd)

    if dice_per_class:
        dice1 = np.array(dice1)
        dice2 = np.array(dice2)
        tqdm.write('Dice (background-only) = {:.2f} ± {:.2f}'.format(dice1.mean() * 100, dice1.std() * 100))
        tqdm.write('Dice (foreground-only) = {:.2f} ± {:.2f}'.format(dice2.mean() * 100, dice2.std() * 100))

    dice3 = np.array(dice3)
    tqdm.write('Dice (class-mean) = {:.2f} ± {:.2f}'.format(dice3.mean() * 100, dice3.std() * 100))

    if not is_train:
        hd = np.array(hd)
        tqdm.write('HD score = {:.2f} ± {:.2f}'.format(hd.mean(), hd.std()))

    return