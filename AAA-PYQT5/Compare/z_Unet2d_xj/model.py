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
        print(model)
        return model
    except Exception as e:
        print(f"加载模型时出错: {e}")
        return None

# 2. 读取HDR文件
def read_hdr_file(hdr_file_path):
    try:
        hdr_data = {}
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

# 3. 读取RAW文件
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
        # 打印第20个波段的像素值范围
        # print(f"第20个波段的最小值: {np.min(band_20)}")
        # print(f"第20个波段的最大值: {np.max(band_20)}")
        # print(f"第20个波段的前10个像素值: {band_20.flatten()[:10]}")  # 打印前10个像素值
        return raw_data
    except Exception as e:
        print(f"读取 RAW 文件时出错: {e}")
        return None

# 4. 处理图像并进行分割
def preprocess_and_infer(model, img_data):
    # 假设总波段数为 40，选择从中间开始的 16 个波段
    total_bands = img_data.shape[2]  # 获取总的波段数
    center_start = (total_bands // 2) - 8  # 中间部分的起始波段
    center_end = (total_bands // 2) + 8    # 中间部分的结束波段

    img_data = img_data[:, :, center_start:center_end]  # 选择中间的 16 个波段
    print(f"选择中间16个波段: {img_data.shape}")

    # 确保图像尺寸是偶数
    height, width, _ = img_data.shape
    if height % 2 != 0:
        img_data = img_data[:-1, :, :]  # 剪裁掉多余的一行
    if width % 2 != 0:
        img_data = img_data[:, :-1, :]  # 剪裁掉多余的一列

    print(f"裁剪后的图像尺寸: {img_data.shape}")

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

# 5. 保存分割结果
def save_result(output, save_path):
    # 检查输出形状
    print(f"保存前的输出形状: {output.shape}")
    # 提取第一个通道和第二个通道的前20个数
    print("First 20 numbers of the first channel (output[0, :, :]):")
    print(output[0, :, :].flatten()[:10])  # flatten() 用于将二维数组展开为一维数组，然后取前20个数

    print("\nFirst 20 numbers of the second channel (output[1, :, :]):")
    print(output[1, :, :].flatten()[:10])  # 同样处理第二个通道

    segmented = output[1, :, :]  # 选择第二个通道作为目标类别的掩膜

    # 强制二值化，0 -> 0, 1 -> 255
    segmented = (segmented > 0.5).astype(np.uint8) * 255

    # 检查图像是否有异常值
    if np.any(np.isnan(segmented)) or np.any(np.isinf(segmented)):
        print("Error: Image contains NaN or Inf values.")
        return

    # 检查路径是否存在
    if not os.path.exists(os.path.dirname(save_path)):
        print(f"Error: The directory {os.path.dirname(save_path)} does not exist.")
        return

    try:
        # 使用PIL保存图像
        im = Image.fromarray(segmented)
        im.save(save_path, format='TIFF')  # 保存为TIFF格式
        print(f"Segmentation result saved to: {save_path}")
    except Exception as e:
        print(f"Error: Failed to save image to {save_path}. {str(e)}")

# 6. 检查图像尺寸
def check_image_size(height, width):
    # 设定合理的图像尺寸范围（可以根据需求调整）
    min_size = 32  # 最小尺寸
    max_size = 2448  # 最大尺寸

    # 输出尺寸信息
    print(f"Checking image size: Height = {height}, Width = {width}")

    if height < min_size or width < min_size:
        print(f"Warning: Image dimensions are too small (Height = {height}, Width = {width}). Consider resizing.")

    if height > max_size or width > max_size:
        print(f"Warning: Image dimensions are too large (Height = {height}, Width = {width}). Consider resizing.")

    # 如果尺寸过大或过小，可以选择对图像进行预处理（例如，缩放到合适的尺寸）
    # 这里我们可以选择对图像进行缩放处理，如果尺寸超出范围
    if height > max_size or width > max_size:
        print(f"Resizing image to maximum size: ({max_size}, {max_size})")
        # 缩放图像至最大尺寸
        return True
    return False

# 主程序
def main():
    model_path = "/Compare/z_Unet2d_xj\\plgc_best_model.pth"  # 模型路径2
    # hdr_path = "H:\\AAA-PYQT5\\image\\2021-77690-3-10x-roi10-mono_3.hdr"
    # raw_path = "H:\\AAA-PYQT5\\image\\2021-77690-3-10x-roi10-mono_3.raw"
    hdr_path = "H:\\AAA-PYQT5\\image\\2021-83319-3-10x-roi14-mono_2.hdr"
    raw_path = "H:\\AAA-PYQT5\\image\\2021-83319-3-10x-roi14-mono_2.raw"
    # result_save_path = "H:\\AAA-PYQT5\\image\\mdc1.tiff"  # 保存分割结果为TIFF格式
    result_save_path = "H:\\AAA-PYQT5\\image\\plgc319.tiff"  # 保存分割结果为TIFF格式

    # 1. 读取HDR文件并提取元数据
    hdr_data = read_hdr_file(hdr_path)
    if hdr_data is None:
        print("无法读取 HDR 文件.")
        return

    width = hdr_data['width']
    height = hdr_data['height']
    band_count = hdr_data['bands']
    print(f"图像宽度: {width}, 高度: {height}, 波段数: {band_count}")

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
