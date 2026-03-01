import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from monai.losses.dice import DiceLoss as MonaiDiceLoss
from monai.losses.dice import DiceCELoss
# from utils.utils import softmax_helper, compute_pred_dtm, compute_gt_dtm

# 交叉熵损失
class CELoss(nn.Module):
    def __init__(self, num_classes=2, ignore_index=0):
        super().__init__()
        self.num_classes = num_classes
        self.ignore_index = ignore_index

    def forward(self, prediction, target):
        return F.cross_entropy(prediction, target.long(), ignore_index=self.ignore_index)

#加权交叉熵损失
class WeightedCrossEntropy(nn.Module):
    def __init__(self, ignore_index, num_classes):
        super().__init__()
        self.ignore_index = ignore_index
        self.num_classes = num_classes
        self.max_value = 7

    def forward(self, prediction, target):
        self.class_weight = torch.FloatTensor(self.num_classes).zero_().to(target.device) + 1
        self.often_weight = torch.FloatTensor(self.num_classes).zero_().to(target.device) + 1

        weight = torch.FloatTensor(self.num_classes).zero_().to(target.device)
        weight += 1  # Default class_weight
        count = torch.FloatTensor(self.num_classes).zero_().to(target.device)
        often = torch.FloatTensor(self.num_classes).zero_().to(target.device)
        often += 1  # Default often_weight

        b, d, h, w = target.shape
        for i in range(self.num_classes):
            count[i] = torch.sum(target == i)  # Count pixels of each class in the target
            if count[i] < 64 * 64 * b:  # small object detection
                weight[i] = self.max_value

        often[count == 0] = self.max_value
        self.often_weight = 0.9 * self.often_weight + 0.1 * often
        self.class_weight = weight * self.often_weight

        prediction = prediction.view(b * d * h * w, self.num_classes)
        target = target.view(b * d * h * w)

        return F.cross_entropy(prediction, target.long(), weight=self.class_weight, ignore_index=self.ignore_index)

# LS损失
class LovaszSoftmax(nn.Module):
    def __init__(self):
        super(LovaszSoftmax, self).__init__()

    def _lovasz_grad(self, gt_sorted):
        """
        Computes gradient of the Lovasz extension w.r.t sorted errors
        See Alg. 1 in paper

        https://github.com/bermanmaxim/LovaszSoftmax/blob/master/pytorch/lovasz_losses.py
        """
        p = len(gt_sorted)
        gts = gt_sorted.sum()
        intersection = gts - gt_sorted.float().cumsum(0)
        union = gts + (1 - gt_sorted).float().cumsum(0)

        # Jaccard索引（IoU score） = intersection / union
        # Jaccard损失 = 1 - Jaccard索引
        jaccard = 1. - intersection / union
        if p > 1:  # cover 1-pixel case
            jaccard[1:p] = jaccard[1:p] - jaccard[0:-1]
        return jaccard

    def forward(self, input, target, ignore_index=None):
        B, N_CLASS, H, W = input.shape
        input = input.permute(0, 2, 3, 1).contiguous().view(-1, N_CLASS)  # [B * H * W, N_CLASS]
        target = target.view(-1)  # [B * H * W, ]
        # target = target // 255

        if ignore_index is None:
            pass
        else:
            mask = (target != ignore_index)
            input = input[mask.nonzero().squeeze()]
            target = target[mask]

        if input.numel() == 0:  # 处理边缘情况，当没有有效预测时，梯度应该是0
            return input * 0

        N_CLASS = input.shape[1]
        assert N_CLASS > 1
        loss = []
        for c in range(N_CLASS):
            foreground = (target == c).float()
            if foreground.sum() == 0:
                continue
            predict = input[:, c]
            loss_c = (torch.autograd.Variable(foreground) - predict).abs()  # 第c个类别的pixel errors
            loss_c_sorted, loss_idx = torch.sort(loss_c, 0, descending=True)
            foreground_sorted = foreground[loss_idx]
            grad = self._lovasz_grad(foreground_sorted)  # 根据降序排列的前景标记计算Lovasz梯度（定义式中的Jaccard系数）
            loss.append(torch.dot(loss_c_sorted, torch.autograd.Variable(grad)))  # 点积：损失和梯度之间的加权和

        loss = torch.stack(loss)
        return loss.mean()

# Dice损失
class DiceLoss(nn.Module):
    def __init__(self, n_classes=2, include_background=True, softmax=False, squared_pred=True, weight=None, redunction='mean'):
        super(DiceLoss, self).__init__()
        self.n_classes = n_classes
        self.include_background = include_background
        self.softmax = softmax
        self.squared_pred = squared_pred
        self.weight = weight
        self.reduction = redunction

    def _dice_loss(self, score, target):
        target = target.float()
        smooth = 1e-5
        dim = torch.arange(2, len(score.shape)).tolist()   # dim = (-2, -1)
        intersect = torch.sum(score * target, dim=dim)
        if self.squared_pred:
            y_sum = torch.sum(target * target, dim=dim)
            z_sum = torch.sum(score * score, dim=dim)
        else:
            y_sum = torch.sum(target, dim=dim)
            z_sum = torch.sum(score, dim=dim)
        loss = 1 - (2 * intersect + smooth) / (z_sum + y_sum + smooth)
        return loss.mean()

    def forward(self, inputs, target):
        if self.softmax:
            inputs = torch.softmax(inputs, dim=1)

        target = F.one_hot(target.long(), num_classes=inputs.shape[1]).permute(0, 3, 1, 2).float()
        assert inputs.size() == target.size(), (
            'predict {} & target {} shape do not match'.format(inputs.size(), target.size()))

        if self.weight is None:
            self.weight = [1] * self.n_classes

        loss = 0.0
        for i in range(0 if self.include_background else 1, self.n_classes):
            dice = self._dice_loss(inputs[:, i], target[:, i])
            loss += dice * self.weight[i]

        den = self.n_classes if self.include_background else (self.n_classes - 1)
        return (loss / den) if self.reduction == 'mean' else loss

#二元Dice损失
class BinaryDiceLoss(nn.Module):
    def __init__(self, smooth=1e-6, include_background=True, squared_pred=True, one_hot=True, reduction='mean'):
        super(BinaryDiceLoss, self).__init__()
        self.smooth = smooth
        self.include_background = include_background
        self.squared_pred = squared_pred
        self.reduction = reduction
        self.one_hot = one_hot

    def forward(self, predict, target):    # input:[B, C, H, W]   target:[B, H, W]
        if self.one_hot:
            target = F.one_hot(target.long(), num_classes=predict.shape[1]).permute(0, 3, 1, 2).float()   # [B, C, H, W]

        if not self.include_background:
            predict = predict[:, 1:]
            target = target[:, 1:]

        predict = rearrange(predict, 'b c h w -> (b c) (h w)')
        target = rearrange(target, 'b c h w -> (b c) (h w)')
        if self.squared_pred:
            den = torch.sum(target * target, dim=1) + torch.sum(predict * predict, dim=1)
        else:
            den = torch.sum(predict, dim=1) + torch.sum(target, dim=1)
        num = torch.sum(predict * target, dim=1)
        loss = 1 - (2 * num + self.smooth) / (den + self.smooth)
        return loss.mean() if self.reduction == 'mean' else loss

# HDLoss损失
class HDLoss(nn.Module):
    def __init__(self):
        """
        compute haudorff loss for binary segmentation
        https://arxiv.org/pdf/1904.10030v1.pdf
        """
        super(HDLoss, self).__init__()

    def forward(self, net_output, gt):
        """
        net_output: (batch_size, c, x,y,z)
        target: ground truth, shape: (batch_size, c, x,y,z)
        """
        pass
        # from utils.utils import softmax_helper, compute_pred_dtm, compute_gt_dtm

        # net_output = softmax_helper(net_output)
        # one hot code for gt
#         with torch.no_grad():
#             if len(net_output.shape) != len(gt.shape):
#                 gt = gt.view((gt.shape[0], 1, *gt.shape[1:]))
#
#             if all([i == j for i, j in zip(net_output.shape, gt.shape)]):
#                 # if this is the case then gt is probably already a one hot encoding
#                 y_onehot = gt
#             else:
#                 gt = gt.long()
#                 y_onehot = torch.zeros(net_output.shape)
#                 if net_output.device.type == "cuda":
#                     y_onehot = y_onehot.cuda(net_output.device.index)
#                 y_onehot.scatter_(1, gt, 1)
#         # print('hd loss.py', net_output.shape, y_onehot.shape)
#
#         # with torch.no_grad():
#         #     pc_dist = compute_pred_dtm(net_output.cpu().numpy(), net_output.shape)
#         #     gt_dist = compute_gt_dtm(y_onehot.cpu().numpy(), net_output.shape)
#         #     dist = pc_dist ** 2 + gt_dist ** 2  # \alpha=2 in eq(8)
#         #     # print('pc_dist.shape: ', pc_dist.shape, 'gt_dist.shape', gt_dist.shape)
#         #
#         # pred_error = (net_output - y_onehot) ** 2
#         #
#         # dist = torch.from_numpy(dist)
#         # if dist.device != pred_error.device:
#         #     dist = dist.to(pred_error.device).type(torch.float32)
#         #
#         # multipled = torch.einsum("bcxy,bcxy->bcxy", pred_error[:, 1:, ...], dist[:, 1:, ...])
#         # hd_loss = multipled.mean()
#         # return hd_loss
#
# #Sobel损失
# class SobelLoss(nn.Module):
#     def __init__(self, num_classes=2):
#         super(SobelLoss, self).__init__()
#         self.conv1x1 = nn.Conv2d(num_classes, 1, 1).cuda()
#
#     def _sobel_conv(self, pred):
#         sobel_x = torch.tensor([[[-3, 0, 3], [-10, 0, 10], [-3, 0, 3]]]).to(torch.float32)
#         sobel_y = torch.tensor([[[-3, -10, -3], [0, 0, 0], [3, 10, 3]]]).to(torch.float32)
#         sobel_x = torch.unsqueeze(sobel_x, 0).cuda(pred.device)
#         sobel_y = torch.unsqueeze(sobel_y, 0).cuda(pred.device)
#
#         edge_x = F.conv2d(pred, sobel_x, stride=1, padding=1)
#         edge_y = F.conv2d(pred, sobel_y, stride=1, padding=1)
#         pred_edge = 0.5 * torch.abs(edge_x) + 0.5 * torch.abs(edge_y)
#         return pred_edge
#
#     def forward(self, pred, mask):
#         pred = self.conv1x1(pred)
#         pred = self._sobel_conv(pred)
#         pred = torch.tanh(pred)
#
#         mask = mask.unsqueeze(1)
#         weit = 1 + 5 * torch.abs(F.avg_pool2d(mask, kernel_size=31, stride=1, padding=15) - mask)
#
#         wbce = F.binary_cross_entropy(pred, mask)
#         wbce = (weit * wbce).sum(dim=(2, 3)) / weit.sum(dim=(2, 3))
#
#         inter = ((pred * mask) * weit).sum(dim=(2, 3))
#         union = ((pred + mask) * weit).sum(dim=(2, 3))
#         wiou = 1 - (inter + 1) / (union - inter + 1)
#
#         loss = (wbce + wiou).mean()
#         return loss
#
#
# if __name__ == "__main__":
#     # 初始化配置
#     torch.manual_seed(123)
#     torch.cuda.manual_seed_all(123)
#
#     ''' ==================== 2-class ==================== '''
#     N_CLASS = 2
#     Include_background = True
#     Squared_pred = True
#     pred = torch.sigmoid(torch.rand((4, N_CLASS, 64, 64)))# 预测值，4个样本，2个类别，64x64图像
#     mask = torch.randint(0, N_CLASS, (4, 64, 64))# 目标值，4个样本，64x64图像，标签为0或1
#     mask_one_hot = F.one_hot(mask, num_classes=N_CLASS)# 将目标值转换为One-hot编码
#     mask_one_hot = rearrange(mask_one_hot, 'b h w n -> b n h w').float()# 重排以符合输入形状
#     print(f'pred (B,N,H,W): {pred.shape}\nmask (B,H,W): {mask.shape}\n')
#
#     criterion = BinaryDiceLoss(include_background=Include_background, squared_pred=Squared_pred, one_hot=False)
#     loss = criterion(pred, mask_one_hot)
#     print(f"BinaryDiceLoss: {loss.item()}")
#
#     criterion3 = MonaiDiceLoss(include_background=Include_background, squared_pred=Squared_pred)
#     loss3 = criterion3(pred, mask_one_hot)  # input: probabilities for each class (BNHW[D])   target: one-hot (BNHW[D])
#     print(f"Monai.DiceLoss: {loss3.item()}")
#
#     ''' ==================== multi-class ==================== '''
    # N_CLASS = 4
    # B, D, H, W = 4, 8, 64, 64
    # Include_background = False
    # Squared_pred = True
    # pred = F.softmax(torch.rand((B, N_CLASS, D, H, W)), dim=1)
    # mask = torch.randint(0, N_CLASS, (B, D, H, W))
    # pred_reshape = rearrange(pred, 'b n d h w -> (b d) n h w').float()  # [B,N,D,H,W] -> [B*D,N,H,W]
    # mask_one_hot = F.one_hot(mask, num_classes=N_CLASS)
    # mask_one_hot = rearrange(mask_one_hot, 'b d h w n -> (b d) n h w').float()   # [B,D,H,W,N] -> [B*D,N,H,W]
    # print(f'pred (B,N,D,H,W): {pred.shape}\nmask (B,D,H,W): {mask.shape}\n')
    #
    # criterion1 = DiceLoss(include_background=Include_background, n_classes=N_CLASS, squared_pred=Squared_pred)
    # loss1 = criterion1(pred, mask)
    # print(f"DiceLoss V1: {round(loss1.item(), 6)}")
    #
    # criterion3 = MonaiDiceLoss(include_background=Include_background, squared_pred=Squared_pred)
    # loss3 = criterion3(pred_reshape, mask_one_hot)   # input: probabilities for each class (BNHW[D])   target: one-hot (BNHW[D])
    # print(f"Monai DiceLoss: {round(loss3.item(), 6)}")






