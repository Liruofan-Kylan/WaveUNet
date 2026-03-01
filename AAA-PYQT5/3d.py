import numpy as np
import tifffile as tiff
import imageio.v2 as imageio
import os

def convert_enp_to_tiff_png(enp_path, output_dir):
    # 读取 .enp 文件 (假设其存储为二进制或numpy数组)
    try:
        with open(enp_path, 'rb') as f:
            data = np.frombuffer(f.read(), dtype=np.uint16)  # 假设数据为 16-bit
    except Exception as e:
        print(f"无法读取 {enp_path}: {e}")
        return

    # 假设图像大小 (需要根据实际情况修改)
    width, height = 612, 512  # 需要确认真实尺寸
    try:
        image = data.reshape((height, width))
    except ValueError:
        print("无法正确解析 .enp 文件，请检查文件格式")
        return

    # 创建输出目录
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # 生成输出路径
    base_name = os.path.splitext(os.path.basename(enp_path))[0]
    tiff_path = os.path.join(output_dir, f"{base_name}.tiff")
    png_path = os.path.join(output_dir, f"{base_name}.png")

    # 保存为 .tiff
    tiff.imwrite(tiff_path, image)
    print(f"TIFF 图像已保存: {tiff_path}")

    # 保存为 .png
    imageio.imwrite(png_path, image)
    print(f"PNG 图像已保存: {png_path}")

# 示例调用
enp_file_path = r"H:\AAA-PYQT5\image\3d.enp"
output_folder = r"H:\AAA-PYQT5\image\output"
convert_enp_to_tiff_png(enp_file_path, output_folder)
