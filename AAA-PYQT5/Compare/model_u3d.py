import torch
import numpy as np
import os
from PIL import Image
import cv2
import matplotlib.pyplot as plt
from Compare.unet3d.model import UNet3D

# 1. 加载模型
def load_model(model_path):
    try:
        # 使用 torch.load() 直接加载完整的模型
        model = torch.load(model_path, weights_only=False, map_location=torch.device('cpu'))
        model.eval()  # 设置为推理模式
        print("模型加载成功.")
        print(model)
        return model
    except Exception as e:
        print(f"加载模型时出错: {e}")
        return None

# 2. 读取HDR文件
def read_hdr_file(hdr_file_path):
    hdr_data = {}
    try:
        with open(hdr_file_path, 'r') as f:
            for line in f:
                if line.startswith("samples"):
                    hdr_data['width'] = int(line.split('=')[1].strip())
                elif line.startswith("lines"):
                    hdr_data['height'] = int(line.split('=')[1].strip())
                elif line.startswith("bands"):
                    hdr_data['bands'] = int(line.split('=')[1].strip())
        return hdr_data
    except Exception as e:
        print(f"读取HDR文件时出错: {e}")
        return None

# 3. 读取 RAW 文件
def read_raw_file(raw_file_path, width, height, band_count):
    try:
        # 读取 RAW 数据，假设数据类型为 np.float32
        raw_data = np.fromfile(raw_file_path, dtype=np.float32)

        # 检查数据大小是否与期望的形状匹配
        expected_size = width * height * band_count
        if raw_data.size != expected_size:
            raise ValueError(f"RAW 文件大小不匹配，实际大小: {raw_data.size}, 预期大小: {expected_size}")

        # 将数据重塑为三维数组(高，宽，波段数)
        raw_data = raw_data.reshape((height, width, band_count))
        print(f"RAW尺寸 : {raw_data.shape}")

        # 可视化第 20 个波段 (索引从0开始，所以第20个波段是索引19)
        band_20 = raw_data[:, :, 19]  # 获取第20个波段
        plt.imshow(band_20, cmap='gray')  # 显示灰度图
        plt.title("Band 20 (Grayscale)")
        plt.colorbar()  # 添加颜色条，帮助理解灰度值
        plt.show()
        return raw_data
    except Exception as e:
        print(f"读取 RAW 文件时出错: {e}")
        return None

# 4. 预处理并推理
def preprocess_and_infer(model, img_data):
    # 选择波段 16:32
    img_data = img_data[:, :, 16:32]

    # 归一化
    img_data = img_data / np.max(img_data)

    # 训练时缩放到 128x144
    img_data = cv2.resize(img_data, (144, 128), interpolation=cv2.INTER_LINEAR)

    # 调整维度 (H, W, C) -> (1, 1, C, H, W)
    img_data = img_data.transpose((2, 0, 1))  # (C, H, W)
    img_data = np.expand_dims(img_data, axis=0)  # (1, C, H, W)
    img_data = np.expand_dims(img_data, axis=0)  # (1, 1, C, H, W)

    # 转换为 PyTorch 张量
    img_tensor = torch.from_numpy(img_data).float()

    # 推理
    with torch.no_grad():
        output = model(img_tensor)

    output = output.squeeze(0).cpu().numpy()
    return output

# 5. 保存分割结果
def save_result(output, save_path):
    segmented = output[1, :, :]  # 选择第二个通道作为目标类别的掩膜

    # 二值化处理
    segmented = (segmented > 0.5).astype(np.uint8) * 255

    # 使用 PIL 保存
    im = Image.fromarray(segmented)
    im.save(save_path, format='TIFF')
    print(f"分割结果已保存: {save_path}")

# 主程序
def main():
    model_path = "H:\\AAA-PYQT5\\Compare\\unet3d\\best_u3d_model.pth"
    hdr_path = "H:\\AAA-PYQT5\\image\\2021-83319-2-10x-roi2-mono_3.hdr"
    raw_path = "H:\\AAA-PYQT5\\image\\2021-83319-2-10x-roi2-mono_3.raw"
    result_save_path = "H:\\AAA-PYQT5\\image\\u3d_segmented_321.tiff"

    # 1. 读取HDR文件并提取元数据
    hdr_data = read_hdr_file(hdr_path)
    if hdr_data is None:
        print("无法读取 HDR 文件.")
        return

    width, height, band_count = hdr_data['width'], hdr_data['height'], hdr_data['bands']

    # 2. 读取RAW文件
    img_data = read_raw_file(raw_path, width, height, band_count)
    if img_data is None:
        print("无法读取 RAW 文件.")
        return

    # 3. 加载模型
    model = load_model(model_path)  # 使用新的 load_model 函数加载整个模型
    if model is None:
        print("加载模型失败.")
        return

    # 4. 进行推理（分割）
    output = preprocess_and_infer(model, img_data)

    # 5. 保存结果
    save_result(output, result_save_path)



if __name__ == "__main__":
    main()
