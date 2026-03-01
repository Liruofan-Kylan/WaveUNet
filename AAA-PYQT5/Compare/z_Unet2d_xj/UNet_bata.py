import torch
import torch.nn as nn
from Compare.z_Unet2d_xj.layers import unetConv2, unetUp
from Compare.z_Unet2d_xj.utils import init_weights


# class UNet(nn.Module):
#     def __init__(self, in_channels=1, n_classes=2, feature_scale=1, is_deconv=True, is_batchnorm=True):
#         super(UNet, self).__init__()
#         self.in_channels = in_channels
#         self.feature_scale = feature_scale
#         self.is_deconv = is_deconv
#         self.is_batchnorm = is_batchnorm
#
#         filters = [64, 128, 256, 512]
#         filters = [int(x / self.feature_scale) for x in filters]
#         print(f"z_Unet2d_xj filters: {filters}")
#         # downsampling
#         self.maxpool = nn.MaxPool2d(kernel_size=2)
#         self.conv1 = unetConv2(self.in_channels, filters[0], self.is_batchnorm)
#         self.conv2 = unetConv2(filters[0], filters[1], self.is_batchnorm)
#         self.conv3 = unetConv2(filters[1], filters[2], self.is_batchnorm)
#         self.center = unetConv2(filters[2], filters[3], self.is_batchnorm)
#         # upsampling
#         self.up_concat3 = unetUp(filters[3], filters[2], self.is_deconv)
#         self.up_concat2 = unetUp(filters[2], filters[1], self.is_deconv)
#         self.up_concat1 = unetUp(filters[1], filters[0], self.is_deconv)
#         # final conv (without any concat)
#         self.final = nn.Conv2d(filters[0], n_classes, 1)
#         self.active = torch.nn.Sigmoid()
#         # initialise weights
#         for m in self.modules():
#             if isinstance(m, nn.Conv2d):
#                 init_weights(m, init_type='kaiming')
#             elif isinstance(m, nn.BatchNorm2d):
#                 init_weights(m, init_type='kaiming')
#
#     def forward(self, inputs):
#     # def forward(self, inputs, fname):
#         layer = 1
#
#         conv1 = self.conv1(inputs)  # [1,64,256,288]
#         # conv1, layer = self.conv1(inputs, fname, layer)  # [1,64,256,288]
#         maxpool1 = self.maxpool(conv1)  # [1,64,128,144]
#
#         conv2 = self.conv2(maxpool1)  # [1,128,128,144]
#         # conv2, layer = self.conv2(maxpool1, fname, layer)  # [1,128,128,144]
#         maxpool2 = self.maxpool(conv2)  # [1,128,64,72]
#
#         conv3 = self.conv3(maxpool2)  # [1,256,64,72]
#         # conv3, layer = self.conv3(maxpool2, fname, layer)  # [1,256,64,72]
#         maxpool3 = self.maxpool(conv3)  # [1,256,32,36]
#
#         center = self.center(maxpool3)  # [1,512,32,36]
#         # center, layer = self.center(maxpool3, fname, layer)  # [1,512,32,36]
#
#         up3 = self.up_concat3(center, conv3)  # 64*128*128
#         up2 = self.up_concat2(up3, conv2)  # 32*256*256
#         up1 = self.up_concat1(up2, conv1)  # 16*512*512
#         # up3, layer = self.up_concat3(center, fname, layer, conv3)
#         # up2, layer = self.up_concat2(up3, fname, layer, conv2)
#         # up1, layer = self.up_concat1(up2, fname, layer,  conv1)
#
#         final = self.final(up1)
#         final = self.active(final)
#         return final


class UNet2(nn.Module):

    def __init__(self, in_channels=1, n_classes=2, feature_scale=2, is_deconv=True, is_batchnorm=True):
        super(UNet2, self).__init__()
        self.in_channels = in_channels
        self.feature_scale = feature_scale
        self.is_deconv = is_deconv
        self.is_batchnorm = is_batchnorm

        filters = [64, 128, 256, 512, 1024]
        filters = [int(x / self.feature_scale) for x in filters]
        print(f"filters {filters}")
        # downsampling
        self.maxpool = nn.MaxPool2d(kernel_size=2)
        self.conv1 = unetConv2(self.in_channels, filters[0], self.is_batchnorm)
        self.conv2 = unetConv2(filters[0], filters[1], self.is_batchnorm)
        self.conv3 = unetConv2(filters[1], filters[2], self.is_batchnorm)
        self.conv4 = unetConv2(filters[2], filters[3], self.is_batchnorm)
        self.center = unetConv2(filters[3], filters[4], self.is_batchnorm)
        # upsampling
        self.up_concat4 = unetUp(filters[4], filters[3], self.is_deconv)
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
        conv1 = self.conv1(inputs)  # 16*512*512
        maxpool1 = self.maxpool(conv1)  # 16*256*256

        conv2 = self.conv2(maxpool1)  # 32*256*256
        maxpool2 = self.maxpool(conv2)  # 32*128*128

        conv3 = self.conv3(maxpool2)  # 64*128*128
        maxpool3 = self.maxpool(conv3)  # 64*64*64

        conv4 = self.conv4(maxpool3)  # 128*64*64
        maxpool4 = self.maxpool(conv4)  # 128*32*32

        center = self.center(maxpool4)  # 256*32*32
        up4 = self.up_concat3(center, conv4)  # 128*64*64
        up3 = self.up_concat3(up4, conv3)  # 64*128*128
        up2 = self.up_concat2(up3, conv2)  # 32*256*256
        up1 = self.up_concat1(up2, conv1)  # 16*512*512

        final = self.final(up1)
        final = self.active(final)
        return final


# class UNetV2(nn.Module):
#
#     def __init__(self, in_channels=1, n_classes=2, depth=8, feature_scale=1, is_deconv=True, is_batchnorm=True):
#         super(UNetV2, self).__init__()
#         self.in_channels = in_channels
#         self.feature_scale = feature_scale
#         self.n_classes = n_classes
#         self.depth = depth
#         self.is_deconv = is_deconv
#         self.is_batchnorm = is_batchnorm
#
#         filters = [64, 128, 256, 512]
#         filters = [int(x / self.feature_scale) for x in filters]
#         print(f"z_Unet2d_xj filters: {filters}")
#         # downsampling
#         self.maxpool = nn.MaxPool2d(kernel_size=2)
#         self.conv1 = unetConv2(self.in_channels, filters[0], self.is_batchnorm)
#         self.conv2 = unetConv2(filters[0], filters[1], self.is_batchnorm)
#         self.conv3 = unetConv2(filters[1], filters[2], self.is_batchnorm)
#         self.center = unetConv2(filters[2], filters[3], self.is_batchnorm)
#         # upsampling
#         self.up_concat3 = unetUp(filters[3], filters[2], self.is_deconv)
#         self.up_concat2 = unetUp(filters[2], filters[1], self.is_deconv)
#         self.up_concat1 = unetUp(filters[1], filters[0], self.is_deconv)
#         # final conv (without any concat)
#         self.final = nn.Conv2d(filters[0], depth, 1)
#         # self.final = nn.Conv2d(filters[0], n_classes * depth, 1)
#         self.seg_conv = nn.Conv3d(1, n_classes, 1)
#         self.active = torch.nn.Softmax(dim=1)
#         # initialise weights
#         for m in self.modules():
#             if isinstance(m, nn.Conv2d):
#                 init_weights(m, init_type='kaiming')
#             elif isinstance(m, nn.BatchNorm2d):
#                 init_weights(m, init_type='kaiming')
#
#     def forward(self, inputs):  # [b,1,d,h,w]
#         inputs = inputs.squeeze(1)
#
#         conv1 = self.conv1(inputs)  # [1,64,160,160]
#         maxpool1 = self.maxpool(conv1)  # [1,64,80,80]
#
#         conv2 = self.conv2(maxpool1)  # [1,128,80,80]
#         maxpool2 = self.maxpool(conv2)  # [1,128,40,40]
#
#         conv3 = self.conv3(maxpool2)  # [1,256,40,40]
#         maxpool3 = self.maxpool(conv3)  # [1,256,20,20]
#
#         center = self.center(maxpool3)  # [1,512,20,20]
#         up3 = self.up_concat3(center, conv3)  # [1,256,40,40]
#         up2 = self.up_concat2(up3, conv2)  # [1,128,80,80]
#         up1 = self.up_concat1(up2, conv1)  # [1,64,160,160]
#
#         final = self.final(up1)   # [b,c,h,w] -> [b,d,h,w]
#         final = final.unsqueeze(1)   # [b,1,d,h,w]
#         final = self.seg_conv(final)   # [b,class,d,h,w]
#         final = self.active(final)
#
#         # final = self.final(up1)  # [b,c,h,w] -> [b,n*d,h,w]
#         # final = rearrange(final, 'b (n d) h w -> b n d h w',
#         #                   n=self.n_classes, d=self.depth)
#         # final = self.active(final)
#
#         return final


class UNetV5(nn.Module):
    def __init__(self, in_channels=1, n_classes=4, feature_scale=1, is_deconv=True, is_batchnorm=False):
        super(UNetV5, self).__init__()
        self.in_channels = in_channels
        self.n_classes = n_classes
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
        self.active = torch.nn.Softmax(dim=1)
        # initialise weights
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                init_weights(m, init_type='kaiming')
            elif isinstance(m, nn.BatchNorm2d):
                init_weights(m, init_type='kaiming')

    def forward(self, inputs):  # [b,1,d,h,w]
        inputs = inputs.squeeze(1)
        b, d, h, w = inputs.shape
        slice_outputs = []
        for i in range(d):
            slice_input = inputs[:, i:i + 1, :, :]  # [1,1,160,160]

            conv1 = self.conv1(slice_input)  # [1,64,160,160]
            maxpool1 = self.maxpool(conv1)  # [1,64,80,80]

            conv2 = self.conv2(maxpool1)  # [1,128,80,80]
            maxpool2 = self.maxpool(conv2)  # [1,128,40,40]

            conv3 = self.conv3(maxpool2)  # [1,256,40,40]
            maxpool3 = self.maxpool(conv3)  # [1,256,20,20]

            center = self.center(maxpool3)  # [1,512,20,20]
            up3 = self.up_concat3(center, conv3)  # [1,256,40,40]
            up2 = self.up_concat2(up3, conv2)  # [1,128,80,80]
            up1 = self.up_concat1(up2, conv1)  # [1,64,160,160]

            final = self.final(up1)  # [b,4,h,w]
            slice_outputs.append(final)

        output = torch.stack(slice_outputs, dim=2)   # [b,4,d,h,w]
        output = self.active(output)
        return output


if __name__ == '__main__':
    print('#### Test Case ###')

    x = torch.rand(1, 1, 8, 160, 160).cpu()
    model = UNetV5(in_channels=1, n_classes=4).cpu()
    print(model)

    out = model(x)
    print(out.shape)



