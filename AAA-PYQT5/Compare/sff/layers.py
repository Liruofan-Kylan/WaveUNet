import torch
import torch.nn as nn
from .utils import init_weights
import numpy as np
import matplotlib.pyplot as plt
import os
from matplotlib.ticker import FormatStrFormatter

from Compare.sff.MDAF import MDAF
from Compare.sff.FMS import FMS
import torch.nn.functional as F


class ConvBNReLU(nn.Sequential):
    def __init__(self, in_channels, out_channels, kernel_size=3, dilation=1, stride=1, norm_layer=nn.BatchNorm2d, bias=False):
        super(ConvBNReLU, self).__init__(
            nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, bias=bias,
                      dilation=dilation, stride=stride, padding=((stride - 1) + dilation * (kernel_size - 1)) // 2),
            norm_layer(out_channels),
            nn.ReLU6()
        )

# conv2，3，4层自定义的卷积层
class ConvBN(nn.Sequential):
    #in_channels=192，384，768//out_channels=96，卷积核=3*3，膨胀卷积=1，特征图尺寸不变，归一化层=BatchNorm2d，不使用偏置项
    def __init__(self, in_channels, out_channels, kernel_size=3, dilation=1, stride=1, norm_layer=nn.BatchNorm2d, bias=False):
        super(ConvBN, self).__init__(
            # 192/384/768，96，3*3，False，1，1，padding=(1−1+1×(3−1))//2=1用于在输入特征图的边缘填充额外的像素，以保持输出特征图的尺寸
            nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, bias=bias,
                      dilation=dilation, stride=stride, padding=((stride - 1) + dilation * (kernel_size - 1)) // 2),
            norm_layer(out_channels)
        )

class Conv(nn.Sequential):
    def __init__(self, in_channels, out_channels, kernel_size=3, dilation=1, stride=1, bias=False):
        super(Conv, self).__init__(
            nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, bias=bias,
                      dilation=dilation, stride=stride, padding=((stride - 1) + dilation * (kernel_size - 1)) // 2)
        )

class SeparableConvBNReLU(nn.Sequential):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, dilation=1,
                 norm_layer=nn.BatchNorm2d):
        super(SeparableConvBNReLU, self).__init__(
            nn.Conv2d(in_channels, in_channels, kernel_size, stride=stride, dilation=dilation,
                      padding=((stride - 1) + dilation * (kernel_size - 1)) // 2,
                      groups=in_channels, bias=False),
            norm_layer(out_channels),
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.ReLU6()
        )

class SeparableConvBN(nn.Sequential):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, dilation=1,
                 norm_layer=nn.BatchNorm2d):
        super(SeparableConvBN, self).__init__(
            nn.Conv2d(in_channels, in_channels, kernel_size, stride=stride, dilation=dilation,
                      padding=((stride - 1) + dilation * (kernel_size - 1)) // 2,
                      groups=in_channels, bias=False),
            norm_layer(out_channels),
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        )

class SeparableConv(nn.Sequential):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, dilation=1):
        super(SeparableConv, self).__init__(
            nn.Conv2d(in_channels, in_channels, kernel_size, stride=stride, dilation=dilation,
                      padding=((stride - 1) + dilation * (kernel_size - 1)) // 2,
                      groups=in_channels, bias=False),
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        )

class WF(nn.Module):
    def __init__(self, in_channels=128, decode_channels=128, eps=1e-8):
        super(WF, self).__init__()
        self.pre_conv = Conv(in_channels, decode_channels, kernel_size=1)

        self.weights = nn.Parameter(torch.ones(2, dtype=torch.float32), requires_grad=True)
        self.eps = eps
        self.post_conv = ConvBNReLU(decode_channels, decode_channels, kernel_size=3)

    def forward(self, x, res):

        weights = nn.ReLU()(self.weights)
        fuse_weights = weights / (torch.sum(weights, dim=0) + self.eps)
        x = fuse_weights[0] * self.pre_conv(res) + fuse_weights[1] * x
        x = self.post_conv(x)
        return x

class WS(nn.Module):
    def __init__(self, in_channels=128, decode_channels=128, eps=1e-8):
        super(WS, self).__init__()
        self.pre_conv = Conv(in_channels, in_channels, kernel_size=1)
        self.pre_conv2 = Conv(in_channels, in_channels, kernel_size=1)
        self.weights = nn.Parameter(torch.ones(3, dtype=torch.float32), requires_grad=True)
        self.eps = eps
        self.post_conv = ConvBNReLU(in_channels, decode_channels, kernel_size=3)

    def forward(self, x, res,ade):
        weights = nn.ReLU()(self.weights)
        fuse_weights = weights / (torch.sum(weights, dim=0) + self.eps)
        x = fuse_weights[0] * self.pre_conv(res) + fuse_weights[1] * x + fuse_weights[2]*ade
        x = self.post_conv(x)
        return x

class AuxHead(nn.Module):

    def __init__(self, in_channels=64, num_classes=8):
        super().__init__()
        self.conv = ConvBNReLU(in_channels, in_channels)
        self.drop = nn.Dropout(0.1)
        self.conv_out = Conv(in_channels, num_classes, kernel_size=1)

    def forward(self, x, h, w):
        feat = self.conv(x)
        feat = self.drop(feat)
        feat = self.conv_out(feat)
        feat = F.interpolate(feat, size=(h, w), mode='bilinear', align_corners=False)
        return feat

#################################################################################################################
class unetConv2(nn.Module):
    def __init__(self, in_size, out_size, is_batchnorm, n=2, ks=3, stride=1, padding=1):
        super(unetConv2, self).__init__()#is_batchnorm是True
        self.n = n
        self.ks = ks#卷积核大小3
        self.stride = stride#卷积层步幅1
        self.padding = padding#卷积层填充1
        s = stride
        p = padding
        if is_batchnorm:
            for i in range(1, n+1):#循环迭代n=2次，创建两个卷积层
                conv = nn.Sequential(nn.Conv2d(in_size, out_size, ks, s, p),#卷积层
                                     nn.BatchNorm2d(out_size),#批量归一化层
                                     nn.LeakyReLU(negative_slope=0.1, inplace=True),)#激活函数
                setattr(self, 'conv%d'%i, conv)#迭代创建的卷积层模块conv1,conv2
                in_size = out_size#下一层的输入等于当前输出

        else:
            for i in range(1, n+1):
                conv = nn.Sequential(nn.Conv2d(in_size, out_size, ks, s, p),
                                     nn.GroupNorm(num_groups=1, num_channels=out_size),
                                     nn.LeakyReLU(negative_slope=0.1, inplace=True),)
                setattr(self, 'conv%d'%i, conv)
                in_size = out_size

        # initialise the blocks
        for m in self.children():#初始化所有子层
            init_weights(m, init_type='kaiming')

    def forward(self, inputs, fname=None, layer=None):
        x = inputs
        for i in range(1, self.n+1):#循环n次
            conv = getattr(self, 'conv%d'%i)
            x = conv(x)

            if fname and layer:#保存特征图
                folder = r'D:\Projects\paper_code\dataloader\HSIs_to_show\feature_maps_unet2d\\' + str(layer)
                if not os.path.exists(folder):
                    os.makedirs(folder, exist_ok=True)

                for k in range(x.shape[0]):  # x:[b,c,h,w]
                    mp = x[k].detach().cpu().numpy()
                    mp = np.sum(mp, axis=0)
                    # 将特征图的值进行处理，缩放转换为合适的像素值范围，缩放到[0,255]
                    mp = np.clip((mp / 128) * 255, 0, 255).astype(np.uint8)

                    ax = plt.subplot(1, 1, 1)
                    im = ax.imshow(mp, cmap='coolwarm')
                    ax.axis('off')
                    divider = plt.matplotlib.colorbar.make_axes_gridspec(ax)
                    cbar = plt.colorbar(im, cax=divider[0], orientation='vertical')
                    cbar.formatter = FormatStrFormatter('%.1f')
                    cbar.update_ticks()
                    plt.savefig(os.path.join(folder, fname[k] + str(i) + '.png'))

        return x

class unetUp(nn.Module):
    # in_size=512,out_size=256
    def __init__(self, in_size, out_size, is_deconv, n_concat=2):
        super(unetUp, self).__init__()
        # 512,256
        self.conv = unetConv2(in_size+(n_concat-2)*out_size, out_size, False)
        if is_deconv:
            self.up = nn.ConvTranspose2d(in_size, out_size, kernel_size=2, stride=2, padding=0)
        else:
            self.up = nn.Sequential(nn.UpsamplingBilinear2d(scale_factor=2),nn.Conv2d(in_size, out_size, 1))


        # initialise the blocks
        for m in self.children():
            if m.__class__.__name__.find('unetConv2') != -1: continue
            init_weights(m, init_type='kaiming')

    def forward(self, high_feature, *low_feature):
        outputs0 = self.up(high_feature)

        # for feature in low_feature:
        #     outputs0 = torch.cat([outputs0, feature], 1)#这不是把跳跃连接注释掉了吗
        # outputs0 = self.conv(outputs0)

        for feature in low_feature:
            outputs0 = outputs0 + feature
        # print(outputs0.shape) B, C, H, W
        # fm, fg = SFF(outputs0)
        # print(fm.shape, fg.shape)
        # f = torch.cat([fm, fg], dim=1)
        # print(f.shape) B, c, h, w
        # if c != C:
        #   f = nn.Conv2d(c, C, kernel=1)
        # elif h != H:
        #    f = nn.functional.interpolate(f, scaling_factor=2, mode='bilinear')

        # fusefeature_L,fusefeature_H,glb,local = self.fuseFeature(middleres,imagename)
        # glb = self.MDAF_L(fusefeature_L,glb)
        # local = self.MDAF_H(fusefeature_H,local)
        # res = self.WF1(glb, local)
        # res = F.interpolate(res, size=(res1h, res1w), mode='bicubic', align_corners=False)
        return outputs0

class unetUp_SFF1(nn.Module):  # 进入这层时尺寸为 [8,512,16,18]
    # in_size=512,out_size=256
    def __init__(self, in_size, out_size, is_deconv, n_concat=2, window_size=2):
        super(unetUp_SFF1, self).__init__()
        self.conv = unetConv2(in_size + (n_concat - 2) * out_size, out_size, False)
        if is_deconv:  # 是True
            self.up = nn.ConvTranspose2d(in_size, out_size, kernel_size=2, stride=2, padding=0)
        else:
            self.up = nn.Sequential(nn.UpsamplingBilinear2d(scale_factor=2), nn.Conv2d(in_size, out_size, 1))

        # 加入小波
        self.MDAF_L = MDAF(out_size, num_heads=8, LayerNorm_type='WithBias')
        self.MDAF_H = MDAF(out_size, num_heads=8, LayerNorm_type='WithBias')
        # in_ch=256*3=768,out_ch=256
        self.fuseFeature = FMS(in_ch=out_size, out_ch=out_size, num_heads=8, window_size=window_size)
        self.WF1 = WF(in_channels=out_size, decode_channels=out_size)

        # 只初始化 ConvTranspose2d 层
        for m in self.children():
            if isinstance(m, nn.ConvTranspose2d):  # 只对 ConvTranspose2d 进行初始化
                init_weights(m, init_type='kaiming')

    def forward(self, high_feature, *low_feature):#高是center，低是conv3
        # print(f"打印输入的高层特征形状: {high_feature.shape}")  # [8, 512, 16, 18]
        outputs0 = self.up(high_feature)#对center提取特征
        # print(f"打印经过上采样后的输出形状: {outputs0.shape}")  # [8, 256, 32, 36]

        for feature in low_feature:
            # print(f"打印低层特征形状: {feature.shape}")  # ([8, 256, 32, 36]
            outputs0 = outputs0 + feature  # 将低层特征添加到高层特征中，残差连接
        # print(f"打印添加低层特征后的输出形状: {outputs0.shape}")  # [8, 256, 32, 36]

        fusefeature_L, fusefeature_H, glb, local = self.fuseFeature(outputs0, imagename=None)
        # print(f"打印 fuseFeature 的输出形状s: fusefeature_L={fusefeature_L.shape}, fusefeature_H={fusefeature_H.shape}")  # 打印 fuseFeature 的输出形状
        glb = self.MDAF_L(fusefeature_L, glb)
        local = self.MDAF_H(fusefeature_H, local)
        # print(f"打印经过 MDAF 后的形状glb shape after MDAF_L: {glb.shape}, local shape after MDAF_H: {local.shape}")  # 打印经过 MDAF 后的形状
        res = self.WF1(glb, local)
        # print(f"打印经过 WF1 后的输出形状: {res.shape}")  # 打印经过 WF1 后的输出形状

        # 将结果恢复到原始空间尺寸，是个函数
        res = F.interpolate(res, scale_factor=2, mode='bicubic', align_corners=False)
        # ！！！！！！这里加一步残差连接，如果效果不好就注释掉!!!!!!!
        res = res + outputs0
        # print(f"打印恢复到原始尺寸后的输出形状: {res.shape}")  # 打印恢复到原始尺寸后的输出形状
        return res

class unetUp_SFF2(nn.Module):  # 进入这层时尺寸为 [8,512,16,18]
    # in_size=512,out_size=256
    def __init__(self, in_size, out_size, is_deconv, n_concat=2, window_size=4):
        super(unetUp_SFF2, self).__init__()
        self.conv = unetConv2(in_size + (n_concat - 2) * out_size, out_size, False)
        if is_deconv:  # 是True
            self.up = nn.ConvTranspose2d(in_size, out_size, kernel_size=2, stride=2, padding=0)
        else:
            self.up = nn.Sequential(nn.UpsamplingBilinear2d(scale_factor=2), nn.Conv2d(in_size, out_size, 1))

        # 加入小波
        self.MDAF_L = MDAF(out_size, num_heads=8, LayerNorm_type='WithBias')
        self.MDAF_H = MDAF(out_size, num_heads=8, LayerNorm_type='WithBias')
        # in_ch=256*3=768,out_ch=256
        self.fuseFeature = FMS(in_ch=out_size, out_ch=out_size, num_heads=8, window_size=window_size)
        self.WF1 = WF(in_channels=out_size, decode_channels=out_size)

        # 只初始化 ConvTranspose2d 层
        for m in self.children():
            if isinstance(m, nn.ConvTranspose2d):  # 只对 ConvTranspose2d 进行初始化
                init_weights(m, init_type='kaiming')

    def forward(self, high_feature, *low_feature):
        # print(f"打印输入的高层特征形状: {high_feature.shape}")  # [8, 512, 16, 18]
        outputs0 = self.up(high_feature)
        # print(f"打印经过上采样后的输出形状: {outputs0.shape}")  # [8, 256, 32, 36]

        for feature in low_feature:
            # print(f"打印低层特征形状: {feature.shape}")  # ([8, 256, 32, 36]
            outputs0 = outputs0 + feature  # 将低层特征添加到高层特征中
        # print(f"打印添加低层特征后的输出形状: {outputs0.shape}")  # [8, 256, 32, 36]

        # 1. 使用 Conv2d 调整通道数为 384,原因是输入需要等于三倍输出
        #conv = nn.Conv2d(outputs0.shape[1], 384, kernel_size=1)
        #device = outputs0.device  # 获取当前输入数据的设备
        #conv = conv.to(device)  # 将卷积层迁移到相同的设备
        #outputs0 = conv(outputs0)
        # print(f"打印经过 Conv2d 后的输出形状: {outputs0.shape}")  # 打印经过 Conv2d 后的输出形状([8, 2304, 32, 36]

        # 2. 使用 F.interpolate 调整空间尺寸为 [64, 64]
        # outputs0 = F.interpolate(outputs0, size=(64, 64), mode='bilinear', align_corners=False)
        # print(f"打印调整后的形状 [64, 64] shape: {outputs0.shape}")  # 打印调整后的形状[8, 2304, 1, 1]

        fusefeature_L, fusefeature_H, glb, local = self.fuseFeature(outputs0, imagename=None)
        # print(f"打印 fuseFeature 的输出形状s: fusefeature_L={fusefeature_L.shape}, fusefeature_H={fusefeature_H.shape}")  # 打印 fuseFeature 的输出形状
        glb = self.MDAF_L(fusefeature_L, glb)
        local = self.MDAF_H(fusefeature_H, local)
        # print(f"打印经过 MDAF 后的形状glb shape after MDAF_L: {glb.shape}, local shape after MDAF_H: {local.shape}")  # 打印经过 MDAF 后的形状
        res = self.WF1(glb, local)
        # print(f"打印经过 WF1 后的输出形状: {res.shape}")  # 打印经过 WF1 后的输出形状

        # 将结果恢复到原始空间尺寸
        res = F.interpolate(res, scale_factor=2, mode='bicubic', align_corners=False)
        # res = F.interpolate(res, size=(64, 72), mode='bicubic', align_corners=False)
        # outputs0 = F.interpolate(res, size=(64, 72), mode='bicubic', align_corners=False)
        # ！！！！！！这里加一步残差连接，如果效果不好就注释掉!!!!!!!
        res = res + outputs0
        # size=(32, 36) 这种把size写死的就很专科生
        # print(f"打印恢复到原始尺寸后的输出形状: {res.shape}")  # 打印恢复到原始尺寸后的输出形状
        return res

class unetUp_SFF3(nn.Module):  # 进入这层时尺寸为 [8,512,16,18]
    # in_size=512,out_size=256
    def __init__(self, in_size, out_size, is_deconv, n_concat=2, window_size=8):
        super(unetUp_SFF3, self).__init__()
        self.conv = unetConv2(in_size + (n_concat - 2) * out_size, out_size, False)
        if is_deconv:  # 是True
            self.up = nn.ConvTranspose2d(in_size, out_size, kernel_size=2, stride=2, padding=0)
        else:
            self.up = nn.Sequential(nn.UpsamplingBilinear2d(scale_factor=2), nn.Conv2d(in_size, out_size, 1))

        # 加入小波
        self.MDAF_L = MDAF(out_size, num_heads=8, LayerNorm_type='WithBias')
        self.MDAF_H = MDAF(out_size, num_heads=8, LayerNorm_type='WithBias')
        # in_ch=256*3=768,out_ch=256
        self.fuseFeature = FMS(in_ch=out_size, out_ch=out_size, num_heads=8, window_size=window_size)
        self.WF1 = WF(in_channels=out_size, decode_channels=out_size)

        # 只初始化 ConvTranspose2d 层
        for m in self.children():
            if isinstance(m, nn.ConvTranspose2d):  # 只对 ConvTranspose2d 进行初始化
                init_weights(m, init_type='kaiming')

    def forward(self, high_feature, *low_feature):
        # print(f"打印输入的高层特征形状: {high_feature.shape}")  # [8, 512, 16, 18]
        outputs0 = self.up(high_feature)
        # print(f"打印经过上采样后的输出形状: {outputs0.shape}")  # [8, 256, 32, 36]

        for feature in low_feature:
            # print(f"打印低层特征形状: {feature.shape}")  # ([8, 256, 32, 36]
            outputs0 = outputs0 + feature  # 将低层特征添加到高层特征中
        # print(f"打印添加低层特征后的输出形状: {outputs0.shape}")  # [8, 256, 32, 36]

        # 1. 使用 Conv2d 调整通道数为 384,原因是输入需要等于三倍输出
        #conv = nn.Conv2d(outputs0.shape[1], 384, kernel_size=1)
        #device = outputs0.device  # 获取当前输入数据的设备
        #conv = conv.to(device)  # 将卷积层迁移到相同的设备
        #outputs0 = conv(outputs0)
        # print(f"打印经过 Conv2d 后的输出形状: {outputs0.shape}")  # 打印经过 Conv2d 后的输出形状([8, 2304, 32, 36]

        # 2. 使用 F.interpolate 调整空间尺寸为 [64, 64]
        # outputs0 = F.interpolate(outputs0, size=(128, 128), mode='bilinear', align_corners=False)
        # print(f"打印调整后的形状 [64, 64] shape: {outputs0.shape}")  # 打印调整后的形状[8, 2304, 1, 1]

        fusefeature_L, fusefeature_H, glb, local = self.fuseFeature(outputs0, imagename=None)
        # print(f"打印 fuseFeature 的输出形状s: fusefeature_L={fusefeature_L.shape}, fusefeature_H={fusefeature_H.shape}")  # 打印 fuseFeature 的输出形状
        glb = self.MDAF_L(fusefeature_L, glb)
        local = self.MDAF_H(fusefeature_H, local)
        # print(f"打印经过 MDAF 后的形状glb shape after MDAF_L: {glb.shape}, local shape after MDAF_H: {local.shape}")  # 打印经过 MDAF 后的形状
        res = self.WF1(glb, local)
        # print(f"打印经过 WF1 后的输出形状: {res.shape}")  # 打印经过 WF1 后的输出形状

        # 将结果恢复到原始空间尺寸
        res = F.interpolate(res, scale_factor=2, mode='bicubic', align_corners=False)
        # res = F.interpolate(res, size=(128, 144), mode='bicubic', align_corners=False)
        # outputs0 = F.interpolate(res, size=(128, 144), mode='bicubic', align_corners=False)
        # ！！！！！！这里加一步残差连接，如果效果不好就注释掉!!!!!!!
        res = res + outputs0
        # size=(32, 36) 这种把size写死的就很专科生
        # print(f"打印恢复到原始尺寸后的输出形状: {res.shape}")  # 打印恢复到原始尺寸后的输出形状
        return res

