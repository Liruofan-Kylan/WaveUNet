import torch
import torch.nn as nn
from einops import rearrange
import numpy as np
import os
import cv2
from Compare.unet2d.layers import unetConv2, unetUp
from Compare.unet2d.utils import init_weights
import argparse
import yaml
from torch.utils.data import DataLoader
import torch.optim as optim
from torch.optim import lr_scheduler
from tqdm import tqdm
from collections import OrderedDict
from dataloader import HsiRGBDataset
from Compare.utils.losses import *
from Compare.unet2d.UNet import UNet
from tqdm import tqdm  # 确保已导入tqdm

# 用于从命令行解析配置参数，config对象包含了所有的参数。
def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--name', default='results/my_model', help='results folder name')
    parser.add_argument('--epochs', default=100, type=int, metavar='N')#轮次
    parser.add_argument('-b', '--batch_size', default=8, type=int, metavar='N')#每批次样本数
    parser.add_argument('--num_workers', default=1, type=int)
    parser.add_argument('--n_classes', default=2, type=int)#数据加载时线程数
    parser.add_argument('--resume', default=False, type=bool)
    parser.add_argument('--checkpoint_path', default='results/model-v2-3/model.pkl')#恢复训练时加载的模型路径

    # dataset数据集文件夹路径
    parser.add_argument('--hsi_train', default=r'/root/autodl-tmp/PLGC/train/hyper/images')
    parser.add_argument('--hsi_val', default=r'/root/autodl-tmp/PLGC/val/hyper/images')
    parser.add_argument('--hsi_test', default=r'/root/autodl-tmp/PLGC/test/hyper/images')
    parser.add_argument('--mask_train', default=r'/root/autodl-tmp/PLGC/train/hyper/masks')
    parser.add_argument('--mask_val', default=r'/root/autodl-tmp/PLGC/val/hyper/masks')
    parser.add_argument('--mask_test', default=r'/root/autodl-tmp/PLGC/test/hyper/masks')
    parser.add_argument('--rgb_aligned', default=r'/root/autodl-tmp/PLGC/color_stitch')
    parser.add_argument('--json_root', default=r'/root/autodl-fs/plgc_txt')

    # optimizer优化器和学习率相关
    parser.add_argument('--optimizer', default='Adam')
    parser.add_argument('--lr', '--learning_rate', default=3e-4, type=float, metavar='LR')
    parser.add_argument('--weight_decay', default=1e-4, type=float)

    # scheduler学习率调度器相关
    parser.add_argument('--scheduler', default='MultiStepLR')
    parser.add_argument('--milestones', default='16,23,42,63,78', type=str)
    parser.add_argument('--gamma', default=0.5, type=float)

    # early stopping提前停止的耐心轮次
    parser.add_argument('--early_stopping_patience', default=100, type=int, metavar='N')

    config = parser.parse_args()
    return config


def main():
    config = vars(parse_args())
    # print(config)
    os.makedirs('results/%s' % config['name'], exist_ok=True)
    with open('results/%s/config.yml' % config['name'], 'w') as f:
        yaml.dump(config, f)
    # cudnn.benchmark = True

    # 创建UNet模型
    model = UNet(in_channels=16, n_classes=config['n_classes']).cuda()  # 使用UNet模型
    if config['resume']:
        checkpoint = torch.load(config['checkpoint_path'])
        model.load_state_dict(checkpoint)

    # 定义优化器
    optimizer = optim.Adam(model.parameters(), lr=config['lr'], weight_decay=config['weight_decay'])

    # 定义学习率调度器
    scheduler = lr_scheduler.MultiStepLR(optimizer, milestones=[int(e) for e in config['milestones'].split(',')], gamma=config['gamma'])

    # 定义损失函数
    criterion = nn.CrossEntropyLoss()

    # 加载数据集
    data_ids = {"train": [], "val": []}
    for item in ["train", "val"]:
        path = os.path.join(config["json_root"], item + ".txt")
        with open(path, 'r', encoding='UTF-8') as f:
            data_ids[item] = f.readlines()
    train_ids = [p.split('.')[0] for p in data_ids["train"]]
    val_ids = [p.split('.')[0] for p in data_ids["val"]]

    train_dataset = HsiRGBDataset(img_ids=train_ids, hsi_dir=config['hsi_train'], rgb_dir=config["rgb_aligned"], mask_dir=config['mask_train'])
    val_dataset = HsiRGBDataset(img_ids=val_ids, hsi_dir=config['hsi_val'], rgb_dir=config["rgb_aligned"], mask_dir=config['mask_val'])

    train_loader = DataLoader(train_dataset, batch_size=config["batch_size"], shuffle=True, num_workers=config["num_workers"], pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=config["batch_size"], shuffle=False, num_workers=config["num_workers"], pin_memory=True, drop_last=False)

    # 记录每轮的指标数据
    val_loss_list, dice_list, iou_list, precision_list, recall_list, accuracy_list = [], [], [], [], [], []

    # 训练模型
    best_dice, early_stop_cnt = 0, 0
    best_loss = float('inf')  # 初始化为一个非常大的数
    for epoch in range(config['epochs'] ):
        train_log = train(train_loader, epoch, model, criterion, optimizer, config)  # Pass config here
        val_log = validate(val_loader, epoch, model, criterion, config)  # Pass config here

        # 保存每一轮的指标数据
        val_loss_list.append(val_log['val_loss'])
        dice_list.append(val_log['dice'])
        iou_list.append(val_log['iou'])
        precision_list.append(val_log['precision'])
        recall_list.append(val_log['recall'])
        accuracy_list.append(val_log['accuracy'])

        scheduler.step()

        if val_log['dice'] > best_dice:  # 选择 Dice 最高的模型
            best_dice = val_log['dice']  # 更新 best_dice
            print(f"保存最好的u2d模型轮次在 {epoch + 1}  参数Dice为: {best_dice:.4f}")  # 打印当前最佳的 Dice
            early_stop_cnt = 0
            # 保存模型
            torch.save(model.state_dict(), 'results/%s/model.pkl' % config['name'])
            torch.save(model, 'results/%s/best_u2d_model.pth' % config['name'])

            # 可视化 Dice 值最高的那一轮的所有测试集图像分割结果
            visualize_test_set(model, val_loader, config['name'])

        else:
            early_stop_cnt+= 1

        # 打印每一轮的验证损失和早停计数
        print(f"Epoch {epoch+1}, val_loss: {val_log['val_loss']}, early_stop_cnt: {early_stop_cnt}")

    # 绘制并保存折线图
    plot_metrics(val_loss_list, dice_list, iou_list, precision_list, recall_list, accuracy_list, config['name'])

# 训练过程
def train(train_loader, epoch, model, criterion, optimizer, config):
    model.train()
    train_loss = 0.0
    tbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{config['epochs']} - Training")
    for i, (hsi, rgb, label, fname) in enumerate(tbar):
        hsi, rgb, label = hsi.cuda(), rgb.cuda(), label.cuda()
        label = label.long()
        hsi = hsi.squeeze(1)  # 从 [B, 1, C, H, W] 变为 [B, C, H, W]
        optimizer.zero_grad()
        output = model(hsi)  # 使用UNet进行预测
        loss = criterion(output, label)
        loss.backward()
        optimizer.step()

        train_loss += loss.item()  # 累加损失

        # 更新进度条，显示当前平均损失
        # 通过设置 postfix 来只显示一行更新
        tbar.set_postfix(loss=train_loss / (i + 1), refresh=True)

    return {'train_loss': train_loss / len(train_loader)}

# 保存最优性能那一轮所有的可视化测试集
def visualize_test_set(model, val_loader, model_name):
    model.eval()

    # 遍历验证集所有数据
    with torch.no_grad():
        for i, (hsi, rgb, label, fname) in enumerate(val_loader):
            hsi, rgb, label = hsi.cuda(), rgb.cuda(), label.cuda()
            hsi = hsi.squeeze(1)  # 从 [B, 1, C, H, W] 变为 [B, C, H, W]
            output = model(hsi)
            pred = torch.argmax(output, dim=1)  # 获取预测结果

            # 可视化每一张图像
            for j in range(hsi.size(0)):
                # 使用subplots来代替subplot
                fig, axes = plt.subplots(1, 3, figsize=(12, 6))  # 创建一个1行3列的子图
                axes[0].imshow(rgb[j].cpu().numpy().transpose(1, 2, 0))  # 原始 RGB 图像
                axes[0].set_title(f"Original Image - {fname[j]}")
                axes[0].axis('off')  # 关闭坐标轴

                axes[1].imshow(label[j].cpu().numpy(), cmap='gray')  # 真实标签
                axes[1].set_title("True Label")
                axes[1].axis('off')  # 关闭坐标轴

                axes[2].imshow(pred[j].cpu().numpy(), cmap='gray')  # 分割预测
                axes[2].set_title("Predicted Segmentation")
                axes[2].axis('off')  # 关闭坐标轴

                plt.tight_layout()  # 调整布局

                # 创建保存路径
                save_dir = f"results/{model_name}/u2d_val/test_set_segmentation"
                os.makedirs(save_dir, exist_ok=True)
                save_path = os.path.join(save_dir, f"{fname[j].replace('.jpg', '')}.png")

                try:
                    # 使用透明背景保存图像，避免复杂的渲染
                    plt.savefig(save_path, bbox_inches='tight', pad_inches=0.1, transparent=True)
                except Exception as e:
                    print(f"Error saving image {save_path}: {e}")
                finally:
                    plt.close(fig)  # 关闭图形，释放内存



# 验证过程
def dice_coeff(pred, target):
    smooth = 1e-6  # 防止除零错误
    intersection = (pred * target).sum()
    return (2. * intersection + smooth) / (pred.sum() + target.sum() + smooth)

def iou_coeff(pred, target):
    smooth = 1e-6  # 防止除零错误
    intersection = (pred * target).sum()
    union = pred.sum() + target.sum() - intersection
    return (intersection + smooth) / (union + smooth)

def precision(pred, target):
    smooth = 1e-6
    true_positive = (pred * target).sum()
    false_positive = ((pred == 1) & (target == 0)).sum()
    return (true_positive + smooth) / (true_positive + false_positive + smooth)

def recall(pred, target):
    smooth = 1e-6
    true_positive = (pred * target).sum()
    false_negative = ((pred == 0) & (target == 1)).sum()
    return (true_positive + smooth) / (true_positive + false_negative + smooth)

def accuracy(pred, target):
    correct = (pred == target).sum()
    total = target.numel()
    return correct / total

def validate(val_loader, epoch, model, criterion, config):
    model.eval()
    val_loss = 0.0
    dice = 0.0
    iou = 0.0
    precision_val = 0.0
    recall_val = 0.0
    accuracy_val = 0.0

    with torch.no_grad():
        tbar = tqdm(val_loader, desc=f"Epoch {epoch + 1}/{config['epochs']} - Validation")
        for i, (hsi, rgb, label, fname) in enumerate(tbar):
            hsi, rgb, label = hsi.cuda(), rgb.cuda(), label.cuda()
            label = label.long()
            hsi = hsi.squeeze(1)  # 从 [B, 1, C, H, W] 变为 [B, C, H, W]
            output = model(hsi)
            loss = criterion(output, label)
            val_loss += loss.item()

            pred = torch.argmax(output, dim=1)  # 获取预测结果

            # 计算各种指标
            dice += dice_coeff(pred, label).item()
            iou += iou_coeff(pred, label).item()
            precision_val += precision(pred, label).item()
            recall_val += recall(pred, label).item()
            accuracy_val += accuracy(pred, label).item()

            # 更新验证进度条，显示当前损失
            tbar.set_postfix(
                loss=val_loss / (i + 1),
                dice=dice / (i + 1),
                iou=iou / (i + 1),
                precision=precision_val / (i + 1),
                recall=recall_val / (i + 1),
                accuracy=accuracy_val / (i + 1),
                refresh=True  # 强制刷新进度条
            )

    val_loss /= len(val_loader)
    dice /= len(val_loader)
    iou /= len(val_loader)
    precision_val /= len(val_loader)
    recall_val /= len(val_loader)
    accuracy_val /= len(val_loader)

    print(f'Validation results | Epoch [{epoch+1}] | Loss: {val_loss:.4f} | Dice: {dice:.4f} | IoU: {iou:.4f} | Precision: {precision_val:.4f} | Recall: {recall_val:.4f} | Accuracy: {accuracy_val:.4f}')

    return {'val_loss': val_loss, 'dice': dice, 'iou': iou, 'precision': precision_val, 'recall': recall_val, 'accuracy': accuracy_val}

def plot_metrics(val_loss, dice, iou, precision, recall, accuracy, model_name):
    epochs = range(len(val_loss))
    plt.figure(figsize=(12, 10))

    # 绘制所有的折线图
    plt.subplot(2, 3, 1)
    plt.plot(epochs, val_loss, label='Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.title('Validation Loss')

    plt.subplot(2, 3, 2)
    plt.plot(epochs, dice, label='Dice', color='g')
    plt.xlabel('Epochs')
    plt.ylabel('Dice Coefficient')
    plt.title('Dice Coefficient')

    plt.subplot(2, 3, 3)
    plt.plot(epochs, iou, label='IoU', color='r')
    plt.xlabel('Epochs')
    plt.ylabel('IoU')
    plt.title('IoU')

    plt.subplot(2, 3, 4)
    plt.plot(epochs, precision, label='Precision', color='b')
    plt.xlabel('Epochs')
    plt.ylabel('Precision')
    plt.title('Precision')

    plt.subplot(2, 3, 5)
    plt.plot(epochs, recall, label='Recall', color='orange')
    plt.xlabel('Epochs')
    plt.ylabel('Recall')
    plt.title('Recall')

    plt.subplot(2, 3, 6)
    plt.plot(epochs, accuracy, label='Accuracy', color='purple')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.title('Accuracy')

    plt.tight_layout()
    plt.savefig(f"results/{model_name}/metrics_plot_u2d.png")
    plt.close()

if __name__ == "__main__":
    main()