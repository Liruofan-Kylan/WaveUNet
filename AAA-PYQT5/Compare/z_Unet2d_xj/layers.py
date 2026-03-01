import torch
import torch.nn as nn
from utils import init_weights, save_feature_maps

class unetConv2(nn.Module):
    def __init__(self, in_size, out_size, is_batchnorm, n=2, ks=3, stride=1, padding=1):
        super(unetConv2, self).__init__()
        self.n = n
        self.ks = ks
        self.stride = stride
        self.padding = padding
        s = stride
        p = padding
        if is_batchnorm:
            for i in range(1, n+1):
                conv = nn.Sequential(nn.Conv2d(in_size, out_size, ks, s, p),
                                     nn.BatchNorm2d(out_size),
                                     nn.LeakyReLU(negative_slope=0.1, inplace=True),)
                setattr(self, 'conv%d'%i, conv)
                in_size = out_size

        else:
            for i in range(1, n+1):
                conv = nn.Sequential(nn.Conv2d(in_size, out_size, ks, s, p),
                                     nn.LeakyReLU(negative_slope=0.1, inplace=True),)
                setattr(self, 'conv%d'%i, conv)
                in_size = out_size

        # initialise the blocks
        for m in self.children():
            init_weights(m, init_type='kaiming')

    def forward(self, inputs):
    # def forward(self, inputs, fname=None, layer=None, save=False):
        x = inputs
        for i in range(1, self.n+1):
            conv = getattr(self, 'conv%d'%i)
            x = conv(x)

        #     if save:
        #         froot = r'D:\Projects\paper_code\results\res_plgc\RGB-z_Unet2d_xj\feature_maps\dec_per_conv'
        #         save_feature_maps(x, fname, froot, layer=layer)
        #         layer = layer + 1
        # return x, layer
        return x

class unetUp(nn.Module):
    def __init__(self, in_size, out_size, is_deconv, n_concat=2):
        super(unetUp, self).__init__()
        self.conv = unetConv2(in_size+(n_concat-2)*out_size, out_size, False)
        if is_deconv:
            # self.up = nn.ConvTranspose2d(in_size, out_size, kernel_size=2, stride=2, padding=0)
            self.up = nn.ConvTranspose2d(in_size, out_size, kernel_size=2, stride=2, padding=0, output_padding=1)#3.19因为自己转换的plgc图片修改了这里

        else:
            self.up = nn.Sequential(
                 nn.UpsamplingBilinear2d(scale_factor=2),
                 nn.Conv2d(in_size, out_size, 1))
           
        # initialise the blocks
        for m in self.children():
            if m.__class__.__name__.find('unetConv2') != -1: continue
            init_weights(m, init_type='kaiming')

    # def forward(self, high_feature, *low_feature):
    # # def forward(self, high_feature, fname, layer,  *low_feature):
    #     outputs0 = self.up(high_feature)
    #     for feature in low_feature:
    #         outputs0 = torch.cat([outputs0, feature], 1)
    #
    #     outputs0 = self.conv(outputs0)
    #     # outputs0 = self.conv(outputs0, fname, layer, save=True)
    #     return outputs0

    def forward(self, high_feature, *low_feature):
        outputs0 = self.up(high_feature)

        # 让 outputs0 和 feature 在 H, W 维度匹配
        _, _, h, w = outputs0.shape
        _, _, h_f, w_f = low_feature[0].shape  # 以第一个 low_feature 为准

        # 计算裁剪尺寸
        dh = h - h_f
        dw = w - w_f

        if dh != 0 or dw != 0:
            outputs0 = outputs0[:, :, :h_f, :w_f]  # 只取 feature 的大小范围

        for feature in low_feature:
            outputs0 = torch.cat([outputs0, feature], 1)

        outputs0 = self.conv(outputs0)
        return outputs0


