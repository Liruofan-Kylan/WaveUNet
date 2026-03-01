# 这段代码的整体目标是融合高光谱图像和RGB图像的特征。
# 在该模型中，HsiReWeight 和 RgbReWeight 分别对高光谱图像和RGB图像进行特征加权，
# CMFF 模块将两者加权后的特征进行融合，FeatureCat 则通过1x1卷积层进行最终特征的合并。
# 通过这种跨模态特征融合的策略，模型可以更好地结合不同模态的信息，提升最终的图像分析效果。
import os.path
import torch
import torch.nn as nn
import math
import torch.nn.functional as F
import numpy as np

# 负责将高光谱图像（HSI）和RGB图像的特征连接起来，然后通过一个 1x1 卷积层进行融合
class FeatureCat(nn.Module):
    def __init__(self, hsi_in, rgb_in, num_spectrum):
        super(FeatureCat, self).__init__()
        self.conv1x1 = nn.Conv2d(hsi_in * num_spectrum + rgb_in, hsi_in * num_spectrum, 1, 1)

    def forward(self, f_hsi, f_rgb):
        b, c, s, h, w = f_hsi.shape
        f_hsi = f_hsi.view(b, -1, h, w)
        f_cat = torch.cat((f_hsi, f_rgb), dim=1)
        f_cat = self.conv1x1(f_cat)
        f = f_cat.view(b, c, s, h, w)
        return f

# 在该类中，HsiReWeight 模块加权处理高光谱图像特征，
# RgbReWeight 模块加权处理 RGB 图像特征。
# 最终返回加权后的高光谱和RGB特征。
class CMFF(nn.Module):   # Cross-Modality Feature Fusion Module
    def __init__(self, hsi_in, hsi_out, rgb_in, rgb_out, num_spectrum):
        super(CMFF, self).__init__()
        self.hsi_fusion = HsiReWeight(inp=hsi_in, oup=hsi_out, spectrum=num_spectrum)
        self.rgb_fusion = RgbReWeight(inp=rgb_in, oup=rgb_out, spectrum=num_spectrum)

    def forward(self, f_hsi, f_rgb):
        hsi_fused = self.hsi_fusion(f_hsi, f_rgb)
        rgb_fused = self.rgb_fusion(f_hsi, f_rgb)
        return hsi_fused, rgb_fused

# 在模型中应用了一个改进版的 sigmoid 激活函数，
# 替换了传统的 ReLU6 激活函数，能够提供更平滑的激活输出。
class h_sigmoid(nn.Module):
    def __init__(self, inplace=True):
        super(h_sigmoid, self).__init__()
        # self.relu = nn.ReLU6(inplace=inplace)
        self.relu = nn.GELU()

    def forward(self, x):
        return self.relu(x + 3) / 6

# 这是一个结合 h_sigmoid 激活的 swish 激活函数，
# 使得每个元素 x 与其经过 h_sigmoid 激活后的值相乘，提升网络的非线性表达能力。
class h_swish(nn.Module):
    def __init__(self, inplace=True):
        super(h_swish, self).__init__()
        self.sigmoid = h_sigmoid(inplace=inplace)

    def forward(self, x):
        return x * self.sigmoid(x)

# 通过自适应池化操作对高光谱图像的特征进行加权。在空间维度（h 和 w）和光谱维度（s）上都应用了卷积和池化操作来生成加权的特征。
# 输入：高光谱图像和RGB图像。
# 输出：加权后的高光谱图像特征。
class HsiReWeight(nn.Module):
    def __init__(self, inp, oup, spectrum, reduction=32):
        super(HsiReWeight, self).__init__()
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))

        mip = max(8, inp // reduction)

        self.conv1 = nn.Conv2d(inp, mip, kernel_size=1, stride=1, padding=0)
        self.bn1 = nn.BatchNorm2d(mip)
        self.act = h_swish()

        self.conv_h = nn.Conv2d(mip, oup, kernel_size=1, stride=1, padding=0)
        self.conv_w = nn.Conv2d(mip, oup, kernel_size=1, stride=1, padding=0)

        self.conv_h1 = nn.Conv2d(mip, inp, kernel_size=1, stride=1, padding=0)
        self.conv_w1 = nn.Conv2d(mip, inp, kernel_size=1, stride=1, padding=0)
        self. conv_2d = nn.Conv2d(inp, oup * spectrum, kernel_size=1, stride=1, padding=0)

    def forward(self, f_hsi, f_rgb):   # f_rgb:[b,c1,h,w]   f_hsi:[b,c2,s,h,w]
        ### calculate weights ###
        b, c, h, w = f_rgb.size()
        x_h = self.pool_h(f_rgb)  # [b,c1,h,1]
        x_w = self.pool_w(f_rgb).permute(0, 1, 3, 2)  # [b,c1,1,w] -> [b,c1,w,1]

        y = torch.cat([x_h, x_w], dim=2)   # [b,c1,h+w,1]
        y = self.conv1(y)
        y = self.bn1(y)
        y = self.act(y)

        x_h, x_w = torch.split(y, [h, w], dim=2)
        x_w = x_w.permute(0, 1, 3, 2)

        a_h = self.conv_h(x_h).sigmoid()   # [b,c2,h,1]
        a_w = self.conv_w(x_w).sigmoid()   # [b,c2,1,w]

        W_h = a_h.unsqueeze(2)   # [b,c2,1,h,1]
        W_w = a_w.unsqueeze(2)   # [b,c2,1,1,w]

        ### re-weight ###
        f_hsi = f_hsi * W_w * W_h   # [b,c2,s,h,w]

        a_h = self.conv_h1(x_h).sigmoid()  # [b,c1,h,1]
        a_w = self.conv_w1(x_w).sigmoid()  # [b,c1,1,w]
        f_rgb = f_rgb * a_w * a_h   # [b,c1,h,w]
        f_rgb = self.conv_2d(f_rgb)   # [b,c2*s,h,w]
        b,c,s,h,w = f_hsi.shape
        f_rgb = f_rgb.view(b,c,s,h,w)

        f_hsi = f_hsi + f_rgb

        return f_hsi

# 对RGB图像特征进行加权处理，并结合高光谱特征加权。RGB图像特征经过 conv3d 和其他卷积操作后，与高光谱图像特征融合。
# 输入：高光谱图像和RGB图像的特征。
# 输出：加权后的RGB图像特征
class RgbReWeight(nn.Module):
    def __init__(self, inp, oup, spectrum, reduction=32):
        super(RgbReWeight, self).__init__()
        self.pool_s = nn.AdaptiveAvgPool3d((None, 1, 1))

        mip = max(8, inp // reduction)

        self.conv1 = nn.Conv3d(inp, mip, kernel_size=1, stride=1, padding=0)
        self.bn1 = nn.BatchNorm3d(mip)
        self.act = h_swish()

        self.conv_s = nn.Conv3d(mip, oup, kernel_size=1, stride=1, padding=0)
        self.conv_s1 = nn.Conv3d(mip, inp, kernel_size=1, stride=1, padding=0)

        self.conv3d = nn.Conv3d(oup, 1, kernel_size=1, stride=1)
        self.conv2d = nn.Conv2d(spectrum, oup, kernel_size=1, stride=1)

        self.last = nn.Sequential(nn.Conv2d(oup * spectrum, oup, kernel_size=1, stride=1),
                                  nn.BatchNorm2d(oup),
                                  nn.LeakyReLU(negative_slope=0.1, inplace=True),)

        self.hsi_convert = nn.Sequential(nn.Conv2d(inp * spectrum, oup, kernel_size=1, stride=1),
                                  nn.BatchNorm2d(oup),
                                  nn.LeakyReLU(negative_slope=0.1, inplace=True),)

    def forward(self, f_hsi, f_rgb):   # f_rgb:[b,c1,h,w]   f_hsi:[b,c2,s,h,w]
        ### calculate weights ###
        x_s = self.pool_s(f_hsi)   # [b,c2,s,1,1]

        x_s = self.act(self.bn1(self.conv1(x_s)))   # [b,c2,s,1,1]

        W_s = self.conv_s(x_s).sigmoid()   # [b,c1,s,1,1]

        ### re-weight ###
        f_rgb = f_rgb.unsqueeze(2)   # [b,c1,1,h,w]
        f_rgb = f_rgb * W_s   # [b,c,s,h,w]

        ### reshape ###
        f_rgb = self.conv3d(f_rgb).squeeze(1)   # [b,s,h,w]
        f_rgb = self.conv2d(f_rgb)   # [b,c1,h,w]

        # b, c, s, h, w = f_rgb.shape
        # f_rgb = f_rgb.view(b, c*s, h, w)
        # f_rgb = self.last(f_rgb)

        W_s = self.conv_s1(x_s).sigmoid()
        f_hsi = f_hsi * W_s   # [b,c2,s,h,w]
        b,c,s,h,w = f_hsi.shape
        f_hsi = f_hsi.view(b, c*s, h, w)
        f_hsi = self.hsi_convert(f_hsi)

        f_rgb = f_rgb + f_hsi

        return f_rgb

