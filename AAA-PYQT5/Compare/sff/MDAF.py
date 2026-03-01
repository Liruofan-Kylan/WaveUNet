import torch
import torch.nn as nn
import torch.nn.functional as F
import numbers
from einops import rearrange

# H,W变为H*W
def to_3d(x):
    return rearrange(x, 'b c h w -> b (h w) c')

# H*W变为H,W
def to_4d(x, h, w):
    return rearrange(x, 'b (h w) c -> b c h w', h=h, w=w)

# LayerNorm中用到的,无偏置
class BiasFree_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super(BiasFree_LayerNorm, self).__init__()
        # 检查是不是整数类型
        if isinstance(normalized_shape, numbers.Integral):
            # 转换成一个元组
            normalized_shape = (normalized_shape,)
        # 转换成torch.Size张量形状的类
        normalized_shape = torch.Size(normalized_shape)
        # 检查normalized_shape是不是一个1维的形状
        assert len(normalized_shape) == 1
        # 储存初始化缩放系数
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        # 储存归一化形状
        self.normalized_shape = normalized_shape

    def forward(self, x):
        # 计算输入张量 x 在最后一个维度上的方差。
        sigma = x.var(-1, keepdim=True, unbiased=False)
        # 输入/（标准差+防除0）*缩放系数
        return x / torch.sqrt(sigma + 1e-5) * self.weight#归一化数据进行缩放

# LayerNorm中用到的，有偏置
class WithBias_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super(WithBias_LayerNorm, self).__init__()
        # 检查是不是整数类型
        if isinstance(normalized_shape, numbers.Integral):
            # 转换成一个元组
            normalized_shape = (normalized_shape,)
        # 转换成torch.Size张量形状的类
        normalized_shape = torch.Size(normalized_shape)
        # 检查normalized_shape是不是一个1维的形状
        assert len(normalized_shape) == 1
        # 储存初始化缩放系数
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        # 偏置项
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        # 储存归一化形状
        self.normalized_shape = normalized_shape

    def forward(self, x):
        # 计算输入张量 x 在最后一个维度上的均值。
        mu = x.mean(-1, keepdim=True)
        # 计算输入张量 x 在最后一个维度上的方差。
        sigma = x.var(-1, keepdim=True, unbiased=False)
        #（ （输入-均值）/（标准差+防除0））*缩放系数+偏置值
        return (x - mu) / torch.sqrt(sigma + 1e-5) * self.weight + self.bias

# 归一化层
class LayerNorm(nn.Module):
    # dim输入输出通道数，归一化类型
    def __init__(self, dim, LayerNorm_type):
        super(LayerNorm, self).__init__()
        if LayerNorm_type == 'BiasFree':
            # 就在上面定义的BiasFree_LayerNorm
            self.body = BiasFree_LayerNorm(dim)#不带偏置归一化
        else:
            # 也是在上面定义的WithBias_LayerNorm
            self.body = WithBias_LayerNorm(dim)#带偏置归一化

    def forward(self, x):
        h, w = x.shape[-2:]#提取张量最后两个维度，就是[B,C,H,W]中的H和W
        return to_4d(self.body(to_3d(x)), h, w)#先转三维[B, C, H, W] 转换为 [B, C, H * W]，选择归一化方式，在转回四维[B, C, H * W]转换为[B, C, H, W]


class MDAF(nn.Module):
    # dim输入输出通道数，num_heads多头自注意力注意力机制中的头数，LayerNorm_type归一化的类型
    def __init__(self, dim, num_heads, LayerNorm_type, ):
        super(MDAF, self).__init__()
        self.num_heads = num_heads#等于8
        # 两个归一化层，层的定义就在上面
        self.norm1 = LayerNorm(dim, LayerNorm_type)
        self.norm2 = LayerNorm(dim, LayerNorm_type)
        #输入输出都为dim，卷积核1*1
        self.project_out = nn.Conv2d(dim, dim, kernel_size=1)

        # 对x1，空间尺寸不变
        self.conv1_1_1 = nn.Conv2d(dim, dim, (1, 7), padding=(0, 3), groups=dim)
        self.conv1_1_2 = nn.Conv2d(dim, dim, (1, 11), padding=(0, 5), groups=dim)
        self.conv1_1_3 = nn.Conv2d(dim, dim, (1, 21), padding=(0, 10), groups=dim)
        # 对x1
        self.conv1_2_1 = nn.Conv2d(dim, dim, (7, 1), padding=(3, 0), groups=dim)
        self.conv1_2_2 = nn.Conv2d(dim, dim, (11, 1), padding=(5, 0), groups=dim)
        self.conv1_2_3 = nn.Conv2d(dim, dim, (21, 1), padding=(10, 0), groups=dim)

        # 对x2，空间尺寸不变
        self.conv2_1_1 = nn.Conv2d(dim, dim, (1, 7), padding=(0, 3), groups=dim)
        self.conv2_1_2 = nn.Conv2d(dim, dim, (1, 11), padding=(0, 5), groups=dim)
        self.conv2_1_3 = nn.Conv2d(dim, dim, (1, 21), padding=(0, 10), groups=dim)
        # 对x2
        self.conv2_2_1 = nn.Conv2d(dim, dim, (7, 1), padding=(3, 0), groups=dim)
        self.conv2_2_2 = nn.Conv2d(dim, dim, (11, 1), padding=(5, 0), groups=dim)
        self.conv2_2_3 = nn.Conv2d(dim, dim, (21, 1), padding=(10, 0), groups=dim)



    def forward(self, x1,x2):#MDAF_L和MDAF_H
        b, c, h, w = x1.shape#[B,96,H,W]
        # 归一化#[B,96,H,W]
        x1 = self.norm1(x1)#对x1进行归一化，        self.norm1 = LayerNorm(dim, LayerNorm_type)
        x2 = self.norm2(x2)#对x2进行归一化，        self.norm2 = LayerNorm(dim, LayerNorm_type)

        # 论文图里的多尺度映射#########################################################
        # 计算特征图x1的attn是卷积得到的中间特征图#[B,96,H,W]
        attn_111 = self.conv1_1_1(x1)
        attn_112 = self.conv1_1_2(x1)
        attn_113 = self.conv1_1_3(x1)
        attn_121 = self.conv1_2_1(x1)
        attn_122 = self.conv1_2_2(x1)
        attn_123 = self.conv1_2_3(x1)
        # 计算特征图x2的attn是卷积得到的中间特征图#[B,96,H,W]
        attn_211 = self.conv2_1_1(x2)
        attn_212 = self.conv2_1_2(x2)
        attn_213 = self.conv2_1_3(x2)
        attn_221 = self.conv2_2_1(x2)
        attn_222 = self.conv2_2_2(x2)
        attn_223 = self.conv2_2_3(x2)

        # x1和x2的特征图结果加和，得到输出1和2#[B,96,H,W]
        out1 = attn_111 + attn_112 + attn_113 +attn_121 + attn_122 + attn_123
        out2 = attn_211 + attn_212 + attn_213 +attn_221 + attn_222 + attn_223

        # 1*1的那个卷积层self.project_out = nn.Conv2d(dim, dim, kernel_size=1)
        #[B,96,H,W]
        out1 = self.project_out(out1)
        out2 = self.project_out(out2)
        # 论文图里的多尺度映射#########################################################

        # 自注意力操作
        # rearrange 函数将 out1 和 out2 的形状调整为适合多头自注意力操作的形式。
        # 将特征图的通道数调整为 num_heads =8，并重新排列空间维度
        # 从[B,C,H,W]==>[B,num_heads,H,W,C],num_heads =8
        # [B, num_heads, H, W, C/num_heads]=[B, 8, H, W, 96/8]
        k1 = rearrange(out1, 'b (head c) h w -> b head h (w c)', head=self.num_heads)
        v1 = rearrange(out1, 'b (head c) h w -> b head h (w c)', head=self.num_heads)
        q1 = rearrange(out2, 'b (head c) h w -> b head h (w c)', head=self.num_heads)
        # 从[B,C,H,W]==>[B,num_heads,W,H,C],num_heads =8
        # [B, num_heads, H, W, C/num_heads]=[B, 8, H, W, 96/8]
        k2 = rearrange(out2, 'b (head c) h w -> b head w (h c)', head=self.num_heads)
        v2 = rearrange(out2, 'b (head c) h w -> b head w (h c)', head=self.num_heads)
        q2 = rearrange(out1, 'b (head c) h w -> b head w (h c)', head=self.num_heads)

        # 在特征维度归一化操作
        q1 = torch.nn.functional.normalize(q1, dim=-1)
        q2 = torch.nn.functional.normalize(q2, dim=-1)
        k1 = torch.nn.functional.normalize(k1, dim=-1)
        k2 = torch.nn.functional.normalize(k2, dim=-1)

        # 计算 q1 和 k1 的点积相似度attn1 = (q1 @ k1.transpose(-2, -1))
            # q1 的形状是 [b, num_heads, h, w, c]，k1 的形状是 [b, num_heads, h, w, c]
            # k1.transpose(-2, -1) 对 k1 在 h 和 w 维度上进行转置，形状变成 [b, num_heads, c, h, w]
            # q1 @ k1.transpose(-2, -1) 得到的是一个形状为 [b, num_heads, h, w, h, w] 的相似度矩阵
        attn1 = (q1 @ k1.transpose(-2, -1))
        # 对attn1进行softmax操作，将相似度矩阵 attn1 归一化为一个概率分布
        attn1 = attn1.softmax(dim=-1)
        # attn1和v1矩阵乘法（对所有值向量进行加权平均）+q1查询向量
        out3 = (attn1 @ v1) + q1

        # 计算 q2 和 k2 的点积相似度attn2 = (q2 @ k2.transpose(-2, -1))
        attn2 = (q2 @ k2.transpose(-2, -1))
        attn2 = attn2.softmax(dim=-1)
        out4 = (attn2 @ v2) + q2
        # out3和out4都是[B, 8, H, W, 96/8]

        #[b, num_heads, w, h, c]==》[b, (head * c), h, w]
        out3 = rearrange(out3, 'b head h (w c) -> b (head c) h w', head=self.num_heads, h=h, w=w)
        out4 = rearrange(out4, 'b head w (h c) -> b (head c) h w', head=self.num_heads, h=h, w=w)
        # out3和out4回到[B, 96, H, W]
        # project_out就是那个1*1的卷积层，投影后的特征加上原始输入，表示x1和x2的加权特征
        # 经过多头自注意力和卷积处理后得到的特征
        out = self.project_out(out3) + self.project_out(out4) + x1+x2
        # [B, 96, H, W]与输入尺寸相同
        return out
