import torch
import numpy as np
import spectral
import os
from PIL import Image  # 导入PIL库
# from UNet import UNet  # 假设 UNet2 在你的文件中定义
import numpy as np
import matplotlib.pyplot as plt

# 1. 加载保存的模型
def load_model(model_path):
    try:
        # 使用 torch.load() 直接加载完整的模型
        model = torch.load(model_path, weights_only=False, map_location=torch.device('cpu'))
        model.eval()  # 设置为推理模式
        print("模型加载成功.")
        # print(model)
        return model
    except Exception as e:
        print(f"加载模型时出错: {e}")
        return None

# 2. 读取Numpy格式的高光谱数据
def read_npy_file(npy_file_path):
    try:
        # 直接加载 `.npy` 文件
        img_data = np.load(npy_file_path)

        # 检查数据形状
        if img_data.ndim != 3:
            raise ValueError(f"错误: 期望3D数据 (height, width, bands)，但读取到 {img_data.shape}")

        height, width, band_count = img_data.shape
        print(f"成功加载Numpy文件: 形状 = (高: {height}, 宽: {width}, 波段数: {band_count})")

        # 选择并显示第 20 个波段的灰度图像
        if band_count > 20:
            band_20 = img_data[:, :, 19]
            plt.figure(figsize=(6, 6))
            plt.imshow(band_20, cmap='gray')
            plt.title("Band 20 (Grayscale)")
            plt.colorbar()
            plt.axis("off")  # 关闭坐标轴
            plt.show()

        return img_data
    except Exception as e:
        print(f"读取 NPY 文件时出错: {e}")
        return None

# 4. 处理图像并进行分割
def preprocess_and_infer(model, img_data):
    # 假设总波段数为 40，选择从中间开始的 16 个波段
    total_bands = img_data.shape[2]  # 获取总的波段数
    center_start = (total_bands // 2) - 8  # 中间部分的起始波段
    center_end = (total_bands // 2) + 8    # 中间部分的结束波段

    img_data = img_data[:, :, center_start:center_end]  # 选择中间的 16 个波段
    print(f"选择中间16个波段: {img_data.shape}")

    # 归一化到 [0, 1] 范围
    img_data_normalized = img_data / np.max(img_data)  # 使用最大值归一化到 [0, 1]

    # 扩展为 4D 张量，形状为 (1, 16, height, width)
    img_data_normalized = np.expand_dims(img_data_normalized, axis=0)  # 扩展为 (1, 2048, 2448, 16)
    img_data_normalized = np.transpose(img_data_normalized, (0, 3, 1, 2))  # 转置为 (1, 16, 2048, 2448)

    # 转换为 PyTorch 张量并进行推理
    img_data_normalized = torch.from_numpy(img_data_normalized).float()  # 保持 float32 类型

    with torch.no_grad():
        output = model(img_data_normalized)

    # 处理输出
    output = output.squeeze(0).cpu().numpy()  # 去掉 batch 维度，转换为 NumPy 数组
    return output

# 4. 保存分割结果
def save_result(output, save_path):
    segmented = output[1, :, :]  # 选择第二个通道作为目标类别的掩膜
    segmented = (segmented > 0.5).astype(np.uint8) * 255

    if np.any(np.isnan(segmented)) or np.any(np.isinf(segmented)):
        print("Error: Image contains NaN or Inf values.")
        return

    try:
        im = Image.fromarray(segmented)
        im.save(save_path, format='TIFF')
        print(f"Segmentation result saved to: {save_path}")
    except Exception as e:
        print(f"Error: Failed to save image to {save_path}. {str(e)}")

# 主程序
def main():
    model_path = "/Compare/z_Unet2d_xj\\plgc_best_model.pth"
    # model_path = "H:\\AAA-PYQT5\\Compare\\z_Unet2d_xj\\mdc_best_model.pth"  # 模型路径2

    # npy_path = "H:\\AAA-PYQT5\\image\\2021-77690-3-10x-roi10-mono_3.npy"  # 新的 NPY 文件路径
    # result_save_path = "H:\\AAA-PYQT5\\image\\u2d_npy_77960.tiff"

    # npy_path = "H:\\AAA-PYQT5\\image\\2021-83319-3-10x-roi14-mono_2.npy"  # 新的 NPY 文件路径
    # result_save_path = "H:\\AAA-PYQT5\\image\\u2d_npy_83319.tiff"

    npy_path = "H:\\AAA-PYQT5\\image\\2021-83734-8-10x-roi41-mono_4.npy"  # 新的 NPY 文件路径
    result_save_path = "H:\\AAA-PYQT5\\image\\u2d_npy_83734.tiff"

    # result_save_path = "H:\\AAA-PYQT5\\image\\u2d_npy.tiff"

    # 1. 读取NPY文件
    img_data = read_npy_file(npy_path)
    if img_data is None:
        print("无法读取 NPY 文件.")
        return

    # 2. 加载模型
    model = load_model(model_path)
    if model is None:
        print("加载模型失败.")
        return

    # 3. 进行推理（分割）
    output = preprocess_and_infer(model, img_data)

    # 4. 保存结果
    save_result(output, result_save_path)


if __name__ == "__main__":
    main()
