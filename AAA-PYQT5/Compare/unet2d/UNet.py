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
        self.in_channels = in_channels
        self.feature_scale = feature_scale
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
        conv1 = self.conv1(inputs)  # [1,64,256,288]
        maxpool1 = self.maxpool(conv1)  # [1,64,128,144]

        conv2 = self.conv2(maxpool1)  # [1,128,128,144]
        maxpool2 = self.maxpool(conv2)  # [1,128,64,72]

        conv3 = self.conv3(maxpool2)  # [1,256,64,72]
        maxpool3 = self.maxpool(conv3)  # [1,256,32,36]

        center = self.center(maxpool3)  # [1,512,32,36]

        up3 = self.up_concat3(center, conv3)
        up2 = self.up_concat2(up3, conv2)
        up1 = self.up_concat1(up2, conv1)

        final = self.final(up1)
        final = self.active(final)
        return final


if __name__ == '__main__':
    print('#### Test Case ###')

    x = torch.rand(1, 1, 8, 160, 160).cuda()
    model = UNet(in_channels=1, n_classes=4).cuda()
    print(model)

    out = model(x)
    print(out.shape)



