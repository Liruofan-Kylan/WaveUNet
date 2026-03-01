import torch
import torch.nn as nn
from einops import rearrange
import numpy as np
import os
import cv2
from Compare.unet2d.layers import unetConv2, unetUp
from Compare.unet2d.utils import init_weights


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
        self.maxpool = nn.MaxPool2d(kernel_size=2)
        self.conv1 = unetConv2(self.in_channels, filters[0], self.is_batchnorm)
        self.conv2 = unetConv2(filters[0], filters[1], self.is_batchnorm)
        self.conv3 = unetConv2(filters[1], filters[2], self.is_batchnorm)
        self.center = unetConv2(filters[2], filters[3], self.is_batchnorm)
        # upsampling
        self.up_concat3 = unetUp(filters[3], filters[2], self.is_deconv)
        self.up_concat2 = unetUp(filters[2], filters[1], self.is_deconv)
        self.up_concat1 = unetUp(filters[1], filters[0], self.is_deconv)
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
        print(f"初始输入尺寸: {inputs.shape}")  # 初始输入尺寸

        conv1 = self.conv1(inputs)
        print(f"经过conv1后的尺寸: {conv1.shape}")

        maxpool1 = self.maxpool(conv1)
        print(f"经过maxpool1后的尺寸: {maxpool1.shape}")

        conv2 = self.conv2(maxpool1)
        print(f"经过conv2后的尺寸: {conv2.shape}")

        maxpool2 = self.maxpool(conv2)
        print(f"经过maxpool2后的尺寸: {maxpool2.shape}")

        conv3 = self.conv3(maxpool2)
        print(f"经过conv1后的尺寸: {conv3.shape}")
        maxpool3 = self.maxpool(conv3)
        print(f"maxpool3 Shape: {maxpool3.shape}")

        center = self.center(maxpool3)
        print(f"center Shape: {center.shape}")

        # 上采样和跳跃连接
        up3 = self.up_concat3(center, conv3)
        print(f"up3 (after up_concat3) Shape: {up3.shape}")

        up2 = self.up_concat2(up3, conv2)
        print(f"up2 (after up_concat2) Shape: {up2.shape}")

        up1 = self.up_concat1(up2, conv1)
        print(f"up1 (after up_concat1) Shape: {up1.shape}")

        final = self.final(up1)
        print(f"Final Conv Output Shape: {final.shape}")

        final = self.active(final)
        print(f"Final Output (After Sigmoid) Shape: {final.shape}")

        return final


if __name__ == '__main__':
    print('#### Test Case ###')

    x = torch.rand(8, 16, 128, 144) # 8个样本，16个通道，128x144
    model = UNet(in_channels=16, n_classes=4)
    print(model)

    out = model(x)
    print(f"Final Output Shape: {out.shape}")




