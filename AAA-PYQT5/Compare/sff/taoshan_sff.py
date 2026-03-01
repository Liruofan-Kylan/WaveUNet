import torch
import torch.nn as nn
from einops import rearrange
import numpy as np
import os
import cv2
import torch.backends.cudnn as cudnn
from Compare.layers import unetConv2, unetUp
from Compare.utils import init_weights
import argparse
import yaml
from torch.utils.data import DataLoader#批量操作数据
import torch.optim as optim
from torch.optim import lr_scheduler
from tqdm import tqdm
from collections import OrderedDict
from dataloader import HsiRGBDataset
from utils.losses import *
from utils.matrics import *
from utils.utils import *
from sff.UNet import UNet
from tqdm import tqdm  # 确保已导入tqdm
from scipy.spatial.distance import directed_hausdorff

# 用于从命令行解析配置参数，config对象包含了所有的参数。
def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--name', default='results/my_model', help='results folder name')
    parser.add_argument('--epochs', default=50, type=int, metavar='N')#轮次
    parser.add_argument('-b', '--batch_size', default=8, type=int, metavar='N')#每批次样本数
    parser.add_argument('--num_workers', default=1, type=int)
    parser.add_argument('--n_classes', default=2, type=int)#数据加载时线程数
    parser.add_argument('--resume', default=False, type=bool)#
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
    parser.add_argument('--milestones', default='7,20,50', type=str)
    parser.add_argument('--gamma', default=0.5, type=float)

    # early stopping提前停止的耐心轮次
    parser.add_argument('--early_stopping_patience', default=20, type=int, metavar='N')

    config = parser.parse_args()
    return config


def main():
    config = vars(parse_args())
    # print(config)
    os.makedirs('results/%s' % config['name'], exist_ok=True)
    with open('results/%s/config.yml' % config['name'], 'w') as f:
        yaml.dump(config, f)
    cudnn.benchmark = True

    # 创建UNet模型
    model = UNet(in_channels=16, n_classes=config['n_classes']).cuda()  # 使用UNet模型
    if config['resume']:
        checkpoint = torch.load(config['checkpoint_path'])
        model.load_state_dict(checkpoint)

    # 定义优化器
    params = filter(lambda p: p.requires_grad, model.parameters())
    optimizer = optim.Adam(params, lr=config['lr'], weight_decay=config['weight_decay'])

    # 定义学习率调度器
    scheduler = lr_scheduler.MultiStepLR(optimizer, milestones=[int(e) for e in config['milestones'].split(',')], gamma=config['gamma'])

    # 定义损失函数
    # criterion = nn.CrossEntropyLoss()
    criterion = BinaryDiceLoss(smooth=1e-6, include_background=True, squared_pred=True, one_hot=True, reduction='mean')

    # 加载数据集
    data_ids = {"train": [], "val": []}
    for item in ["train", "val"]:
        path = os.path.join(config["json_root"], item + ".txt")
        with open(path, 'r', encoding='UTF-8') as f:
            data_ids[item] = f.readlines()
        f.close()
    train_ids = [p.split('.')[0] for p in data_ids["train"]]
    val_ids = [p.split('.')[0] for p in data_ids["val"]]

    print("训练开始，初始学习率:")
    print_learning_rate(optimizer)#函数，用来打印学习率
    #HsiRGBDataset是dataloader中的，img_ids=train_ids刚刚读取的
    # print("======加载训练数据train_dataset======")
    train_dataset = HsiRGBDataset(img_ids=train_ids, hsi_dir=config['hsi_train'], rgb_dir=config["rgb_aligned"], mask_dir=config['mask_train'])
    # print("======加载测试数据train_dataset======")
    val_dataset = HsiRGBDataset(img_ids=val_ids, hsi_dir=config['hsi_val'], rgb_dir=config["rgb_aligned"], mask_dir=config['mask_val'])
    # batch_size一批8个，shuffle随机打乱，num_workers子进程数量1，pin_memory加载到cuda固定内存，drop_last舍弃数据不足的批次
    train_loader = DataLoader(train_dataset, batch_size=config["batch_size"], shuffle=True, num_workers=config["num_workers"], pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=config["batch_size"], shuffle=False, num_workers=config["num_workers"], pin_memory=True, drop_last=False)

    # 记录每轮的指标数据
    val_loss_list, dice_list, iou_list, precision_list, recall_list, accuracy_list, hd_list = [], [], [], [], [], [], []

    # 训练模型
    best_dice, early_stop_cnt = 0, 0
    best_loss = float('inf')  # 初始化为一个非常大的数
    # ======================================================================================
    for epoch in range(config['epochs'] ):
        # 调用训练函数train，数据集，轮次，模型，损失函数，学习率，其他参数
        train_log = train(train_loader, epoch, model, criterion, optimizer, config)#返回的是训练的{'train_loss': train_loss.average(), 'train_dice': train_dice.average()}
        # 调用验证函数validate，数据集，轮次，模型，损失函数，学习率，其他参数
        val_log = validate(val_loader, epoch, model, criterion, config, optimizer)

        # 保存每一轮的指标数据
        val_loss_list.append(val_log['val_loss'])
        dice_list.append(val_log['val_dice'])
        iou_list.append(val_log['iou'])
        precision_list.append(val_log['precision'])
        recall_list.append(val_log['recall'])
        accuracy_list.append(val_log['accuracy'])
        hd_list.append(val_log['hd'])

        scheduler.step()

        if val_log['val_dice'] > best_dice:  # 选择 Dice 最高的模型
            best_dice = val_log['val_dice']  # 更新 best_dice
            print(f"保存最好的sff模型轮次在 {epoch + 1}  参数Dice为: {best_dice:.4f}")  # 打印当前最佳的 Dice
            early_stop_cnt = 0
            # 保存模型
            torch.save(model.state_dict(), 'results/%s/model.pkl' % config['name'])
            torch.save(model, 'results/%s/best_sff_model.pth' % config['name'])

            # 可视化 Dice 值最高的那一轮的所有测试集图像分割结果
            visualize_test_set(model, val_loader, config['name'])

        else:
            early_stop_cnt+= 1

        # 打印每一轮的验证损失和早停计数
        # print(f"训练第 {epoch+1}轮, val_loss: {val_log['val_loss']}")
    # ======================================================================================
    # 绘制并保存折线图
    plot_metrics(val_loss_list, dice_list, iou_list, precision_list, recall_list, accuracy_list, hd_list, config['name'])


# 训练过程
def train(train_loader, epoch, model, criterion, optimizer, config):
    model.train()#模型设置为训练模式
    train_loss = AverageMeter()  # 使用AverageMeter来计算损失
    train_dice = AverageMeter()  # 使用AverageMeter来计算Dice系数
    tbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{config['epochs']} - Training")

    # 遍历数据集train_loader，hsi高光谱，mask标签，fname文件名
    for i, (hsi, rgb, label, fname) in enumerate(tbar):
        # print("训练初始hsi形状:", hsi.shape)  # 打印输入的hsi图像形状#[8,16,128,144]
        hsi, label = hsi.cuda(), label.cuda()#移到GPU上
        label = label.long()#将标签转换为long型，与loss函数一起用
        # print("转换完的标签:", label)
        # print("转换完的标签尺寸:", label.size())  #[8,128,144]
        # print("转换完的标签数据类型:", label.dtype)  #torch.int64

        hsi = hsi.squeeze(1)  # 从 [B, 1, C, H, W] 变为 [B, C, H, W]
        # print("训练时移除维度后的高光谱图像尺寸:", hsi.shape)#[8,16,128,144]
        output = model(hsi)  # 使用UNet进行预测，相当于学姐的o1
        # print("训练输出的形状:", output.shape)#[8,2,128,144]

        loss = criterion(output, label)#因为只用了HSI和学姐的融合模型不一样，loss函数也只用了一个

        optimizer.zero_grad()  # 清空梯度
        loss.backward()
        optimizer.step()
        train_loss.update(loss.item(), label.size(0))  # 使用当前批次的大小更新损失

        # 用的是utils文件夹中的utils文件中的cal_seg_metric
        cal_seg_metric(output, label, train_dice)

        # 更新进度条，显示当前平均损失和Dice值
        tbar.set_postfix(loss=train_loss.average(), dice=train_dice.average(), refresh=True)
    # 打印训练结果
    print(f'第 [{epoch+1}] 轮训练完成 | Train Loss: {train_loss.average():.4f} | Train Dice: {train_dice.average():.4f}')

    return {'train_loss': train_loss.average(), 'train_dice': train_dice.average()}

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
                save_dir = f"results/{model_name}/sff_val/test_set_segmentation"
                os.makedirs(save_dir, exist_ok=True)
                save_path = os.path.join(save_dir, f"{fname[j].replace('.jpg', '')}.png")

                try:
                    # 使用透明背景保存图像，避免复杂的渲染
                    plt.savefig(save_path, bbox_inches='tight', pad_inches=0.1, transparent=True)
                except Exception as e:
                    print(f"Error saving image {save_path}: {e}")
                finally:
                    plt.close(fig)  # 关闭图形，释放内存
# 展示学习率
def print_learning_rate(optimizer):
    """打印当前学习率"""
    lr = optimizer.param_groups[0]['lr']
    print(f"当前学习率: {lr:.6e}")  # 以科学计数法格式化打印

# dice
def dice_coeff(pred, target):
    smooth = 1e-6  # 防止除零错误
    intersection = (pred * target).sum()
    return (2. * intersection + smooth) / (pred.sum() + target.sum() + smooth)
# iou
def iou_coeff(pred, target):
    smooth = 1e-6  # 防止除零错误
    intersection = (pred * target).sum()
    union = pred.sum() + target.sum() - intersection
    return (intersection + smooth) / (union + smooth)
# pre
def precision(pred, target):
    smooth = 1e-6
    true_positive = (pred * target).sum()
    false_positive = ((pred == 1) & (target == 0)).sum()
    return (true_positive + smooth) / (true_positive + false_positive + smooth)
# rec
def recall(pred, target):
    smooth = 1e-6
    true_positive = (pred * target).sum()
    false_negative = ((pred == 0) & (target == 1)).sum()
    return (true_positive + smooth) / (true_positive + false_negative + smooth)
# acc
def accuracy(pred, target):
    correct = (pred == target).sum()
    total = target.numel()
    return correct / total
# hd
def hausdorff_distance(pred, target):
    # 将预测和目标转换为二值化边缘点坐标
    pred_points = np.column_stack(np.where(pred.cpu().numpy() > 0))
    target_points = np.column_stack(np.where(target.cpu().numpy() > 0))

    # 如果没有前景点，直接返回一个最大距离
    if pred_points.size == 0 or target_points.size == 0:
        return float('inf')

    # 计算双向 Hausdorff 距离
    forward_hd = directed_hausdorff(pred_points, target_points)[0]
    backward_hd = directed_hausdorff(target_points, pred_points)[0]

    return max(forward_hd, backward_hd)

def validate(val_loader, epoch, model, criterion, config, optimizer):

    # dice = 0.0
    iou = 0.0
    precision_val = 0.0
    recall_val = 0.0
    accuracy_val = 0.0
    hd_val = 0.0  # 新增HD参数

    val_loss, val_dice = AverageMeter(), AverageMeter()

    model.eval()  # 设置为评估模式
    with torch.no_grad():  # 禁用梯度计算
        tbar = tqdm(val_loader, desc=f"Epoch {epoch + 1}/{config['epochs']} - Validation")
        for i, (hsi, rgb, label, fname) in enumerate(tbar):
            # print("验证初始hsi形状:", hsi.shape) #[8,16,128,144]
            hsi, label = hsi.cuda(), label.cuda()#移到GPU上
            hsi = hsi.squeeze(1)  # 从 [B, 1, C, H, W] 变为 [B, C, H, W]
            # print("验证时移除维度后的高光谱图像尺寸:", hsi.shape)  #[8,16,128,144]

            output = model(hsi) # B, 2, H, W相当于学姐的o1
            # print("验证输出的形状:", output.shape)  #[8,2,128,144]

            loss = criterion(output, label)

            val_loss.update(loss.item(), label.shape[0])
            cal_seg_metric(output, label, val_dice)  # 计算 Dice 系数

            pred = torch.argmax(output, dim=1)  # 获取预测结果 [B, H, W]

            # ======== 批量计算Dice、IoU、Precision、Recall、Accuracy ========
            iou += iou_coeff(pred, label).item()
            precision_val += precision(pred, label).item()
            recall_val += recall(pred, label).item()
            accuracy_val += accuracy(pred, label).item()

            # ======== 逐张计算HD ========
            batch_hd = 0.0  # 新增批量HD
            for j in range(pred.shape[0]):  # 遍历batch中的每一张图片
                batch_hd += hausdorff_distance(pred[j], label[j])
            hd_val += batch_hd / pred.shape[0]  # 计算该批次的HD平均值

            # 更新验证进度条
            tbar.set_postfix(
                loss=val_loss.average(),
                dice=val_dice.average(),
                iou=iou / (i + 1),
                precision=precision_val / (i + 1),
                recall=recall_val / (i + 1),
                accuracy=accuracy_val / (i + 1),
                hd=hd_val / (i + 1),
                lr=optimizer.param_groups[0]['lr'],
                refresh=True
            )

    # 最终计算平均指标
    #val_loss /= len(val_loader)
    #dice /= len(val_loader)
    iou /= len(val_loader)
    precision_val /= len(val_loader)
    recall_val /= len(val_loader)
    accuracy_val /= len(val_loader)
    hd_val /= len(val_loader)

    print(f'第 [{epoch+1}] 轮测试完成 | Val Loss: {val_loss.average():.4f} | Val Dice: {val_dice.average():.4f} | IoU: {iou:.4f} | Precision: {precision_val:.4f} | Recall: {recall_val:.4f} | Accuracy: {accuracy_val:.4f} | HD: {hd_val:.4f}')
    print(f'当前学习率: {optimizer.param_groups[0]["lr"]:.6f}')  # 额外打印本轮学习率

    return {
        'val_loss': val_loss.average(),
        'val_dice': val_dice.average(),
        'iou': iou,
        'precision': precision_val,
        'recall': recall_val,
        'accuracy': accuracy_val,
        'hd': hd_val
    }

def plot_metrics(val_loss, val_dice, iou, precision, recall, accuracy, hd, model_name):
    epochs = range(len(val_loss))

    # 增大图形大小，适应3x3布局
    plt.figure(figsize=(18, 15))

    # 绘制验证损失
    plt.subplot(3, 3, 1)
    plt.plot(epochs, val_loss, label='Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.title('Validation Loss')

    # Dice
    plt.subplot(3, 3, 2)
    plt.plot(epochs, val_dice, label='Dice', color='g')
    plt.xlabel('Epochs')
    plt.ylabel('Dice Coefficient')
    plt.title('Dice Coefficient')

    # IoU
    plt.subplot(3, 3, 3)
    plt.plot(epochs, iou, label='IoU', color='r')
    plt.xlabel('Epochs')
    plt.ylabel('IoU')
    plt.title('IoU')

    # Precision
    plt.subplot(3, 3, 4)
    plt.plot(epochs, precision, label='Precision', color='b')
    plt.xlabel('Epochs')
    plt.ylabel('Precision')
    plt.title('Precision')

    # Recall
    plt.subplot(3, 3, 5)
    plt.plot(epochs, recall, label='Recall', color='orange')
    plt.xlabel('Epochs')
    plt.ylabel('Recall')
    plt.title('Recall')

    # Accuracy
    plt.subplot(3, 3, 6)
    plt.plot(epochs, accuracy, label='Accuracy', color='purple')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.title('Accuracy')

    # Hausdorff Distance
    plt.subplot(3, 3, 7)
    plt.plot(epochs, hd, label='Hausdorff Distance', color='brown')
    plt.xlabel('Epochs')
    plt.ylabel('HD')
    plt.title('Hausdorff Distance')

    plt.tight_layout()
    plt.savefig(f"results/{model_name}/metrics_plot_sff.png")
    plt.close()

if __name__ == "__main__":
    main()