import torch
import torch.nn as nn
from einops import rearrange
import numpy as np
import os
import cv2
from Compare.sff.layers import unetConv2, unetUp, unetUp_SFF1,unetUp_SFF2, unetUp_SFF3
from Compare.sff.utils import init_weights


class UNet(nn.Module):
    def __init__(self, in_channels=1, n_classes=2, feature_scale=1, is_deconv=True, is_batchnorm=True):
        super(UNet, self).__init__()
        self.in_channels = in_channels#=1
        self.feature_scale = feature_scale#=1
        self.is_deconv = is_deconv
        self.is_batchnorm = is_batchnorm

        filters = [64, 128, 256, 512]
        filters = [int(x / self.feature_scale) for x in filters]
        print(f"Unet2d filters: {filters}")
        # downsampling
        self.maxpool = nn.MaxPool2d(kernel_size=2)#最大池化层2×2中取最大像素
        self.conv1 = unetConv2(self.in_channels, filters[0], self.is_batchnorm)
        self.conv2 = unetConv2(filters[0], filters[1], self.is_batchnorm)
        self.conv3 = unetConv2(filters[1], filters[2], self.is_batchnorm)
        self.center = unetConv2(filters[2], filters[3], self.is_batchnorm)
        # upsampling
        self.up_concat3 = unetUp_SFF1(filters[3], filters[2], self.is_deconv)#输入512，输出256
        self.up_concat2 = unetUp_SFF2(filters[2], filters[1], self.is_deconv)#输入256，输出128
        self.up_concat1 = unetUp_SFF3(filters[1], filters[0], self.is_deconv)
        # final conv (without any concat)
        self.final = nn.Conv2d(filters[0], n_classes, 1)
        self.active = torch.nn.Sigmoid()
        # initialise weights
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                init_weights(m, init_type='kaiming')
            elif isinstance(m, nn.BatchNorm2d):
                init_weights(m, init_type='kaiming')

    def forward(self, inputs):
        # print(f"初始输入尺寸: {inputs.shape}")  # [8,16,128,144]

        conv1 = self.conv1(inputs)#提取特征
        # print(f"经过conv1后的尺寸: {conv1.shape}")  #[8, 64, 128, 144]
        maxpool1 = self.maxpool(conv1)#宽高压缩到原来二倍
        # print(f"经过maxpool1后的尺寸: {maxpool1.shape}")  #[8, 64, 64, 72]

        conv2 = self.conv2(maxpool1)
        # print(f"经过conv2后的尺寸: {conv2.shape}")  #[8, 128, 64, 72]
        maxpool2 = self.maxpool(conv2)
        # print(f"经过maxpool2后的尺寸: {maxpool2.shape}")  #[8, 128, 32, 36]

        conv3 = self.conv3(maxpool2)
        # print(f"经过conv1后的尺寸: {conv3.shape}")  #[8, 256, 32, 36]
        maxpool3 = self.maxpool(conv3)
        # print(f"maxpool3 Shape: {maxpool3.shape}")  #[8, 256, 16, 18]

        center = self.center(maxpool3)
        # print(f"center Shape: {center.shape}")  #[8, 512, 16, 18]

        # 上采样和残差连接
        up3 = self.up_concat3(center, conv3)
        # print(f"up3 (after up_concat3) Shape: {up3.shape}")  #[8, 256, 32, 36]

        up2 = self.up_concat2(up3, conv2)
        # print(f"up2 (after up_concat2) Shape: {up2.shape}")  #[8, 128, 64, 72]

        up1 = self.up_concat1(up2, conv1)
        # print(f"up1 (after up_concat1) Shape: {up1.shape}")  #[8, 64, 128, 144]

        final = self.final(up1)
        # print(f"Final Conv Output Shape: {final.shape}")  #[8, 2, 128, 144]

        final = self.active(final)
        # print(f"Final Output (After Sigmoid) Shape: {final.shape}")  #[8, 2, 128, 144]

        return final


if __name__ == '__main__':
    print('#### Test Case ###')

    x = torch.rand(8, 16, 128, 144).cuda()  # 8个样本，16个通道，128x144
    model = UNet(in_channels=16, n_classes=4).cuda()
    print(model)

    out = model(x)
    print(f"Final Output Shape: {out.shape}")#[8, 4, 128, 144]




