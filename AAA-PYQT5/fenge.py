import numpy as np
import matplotlib.pyplot as plt
import sys
import torch
import io
import cv2
import datetime
import time
from PyQt5.QtWidgets import QApplication, QMainWindow, QGraphicsScene, QGraphicsView, QLabel, QVBoxLayout, QComboBox, QPushButton, QProgressBar, QFileDialog
from PyQt5.QtGui import QImage, QPixmap
from PyQt5 import QtCore, QtWidgets
from PyQt5 import QtCore, QtGui, QtWidgets
from PIL import Image  # 导入PIL库
sys.path.append(r'H:\AAA-PYQT5\Compare')  # 将自定义的 UNet 类所在路径加入到 sys.path 中
from Compare.unet2d.UNet import UNet  # 导入自定义的 UNet 类
sys.path.append(r'H:\AAA-PYQT5\Compare')
from Compare.sff.UNet import UNet
sys.path.append(r'H:\AAA-PYQT5\Compare')
from Compare.unet3d.model import UNet3D
print(sys.path)

class MyMainWindow(QtWidgets.QMainWindow):
    def __init__(self, raw_data=None):
        super().__init__()
        self.raw_data = raw_data  # 存储传入的光谱数据
        print("猫岛传入的 raw_data:", type(self.raw_data), self.raw_data.shape if isinstance(self.raw_data, np.ndarray) else self.raw_data)
        self.ui = Ui_MainWindow()
        self.ui.setupUi(self)

        self.zoom_factor = 1.0  # 初始化缩放因子

        if isinstance(self.raw_data, np.ndarray):
            self.init_band_selection()

        # 绑定分割按钮点击事件
        self.ui.pushButton_fenge.clicked.connect(self.handle_segmentation)
        self.ui.pushButton_fenge_baocun.clicked.connect(self.save_segmentation_result)  # 保存按钮事件
        self.ui.pushButton_reli.clicked.connect(self.display_heatmap)
        self.ui.pushButton_reli_baocun.clicked.connect(self.save_heatmap)

        # 绑定选择文件和上传按钮
        self.ui.pushButton_mask.clicked.connect(self.select_mask_file)
        self.ui.pushButton_shangchuan.clicked.connect(self.upload_mask_file)

        self.mask_path = None  # 存储用户选择的人工掩膜路径

        # 在日志窗口打印欢迎信息
        self.log_message(f"欢迎使用显微高光谱图像分割系统\n{datetime.date.today()}")

        # 绑定模型选择事件
        self.ui.comboBox_fenge.currentIndexChanged.connect(self.log_selected_model)

        # 绑定按钮点击事件（在 `setupUi()` 或 `initUI()` 方法中添加）
        self.ui.pushButton_baogao.clicked.connect(self.save_log_to_file)

    # 追加日志
    def log_message(self, message):
        """在 textEdit_fenge 追加日志"""
        self.ui.textEdit_fenge.append(message)

    # 记录分割模型
    def log_selected_model(self):
        """记录用户选择的分割模型"""
        selected_model = self.ui.comboBox_fenge.currentText()
        self.log_message(f"用户选择的分割模型: {selected_model}")

    # 保存日志到本地
    def save_log_to_file(self):
        """保存日志到本地文件"""
        log_text = self.ui.textEdit_fenge.toPlainText()  # 获取日志框所有文本
        if not log_text.strip():  # 检查是否为空
            self.log_message("日志为空，无法保存！")
            return

        # 让用户选择保存路径
        options = QFileDialog.Options()
        file_path, _ = QFileDialog.getSaveFileName(self, "保存日志", "", "文本文件 (*.txt);;所有文件 (*)",
                                                   options=options)

        if file_path:  # 确保用户没有取消
            try:
                with open(file_path, "w", encoding="utf-8") as file:
                    file.write(log_text)
                self.log_message(f"日志已成功保存至: {file_path}")
            except Exception as e:
                self.log_message(f"保存日志时出错: {str(e)}")

    # 初始化波段选择框
    def init_band_selection(self):
        num_bands = self.raw_data.shape[-1]  # 获取波段数
        self.ui.comboBox_huidu.addItems([f"Band {i}" for i in range(num_bands)])
        # 绑定选择事件
        self.ui.comboBox_huidu.currentIndexChanged.connect(self.update_grayscale_image)

    # 更新灰度图显示
    def update_grayscale_image(self):
        band_index = self.ui.comboBox_huidu.currentIndex()  # 获取当前选中的波段索引
        grayscale_image = self.raw_data[:, :, band_index]  # 提取该波段数据

        # 归一化到0-255
        normalized_img = ((grayscale_image - grayscale_image.min()) /
                          (grayscale_image.max() - grayscale_image.min()) * 255).astype(np.uint8)

        # 转换为 QImage
        height, width = normalized_img.shape
        q_image = QImage(normalized_img.data, width, height, width, QImage.Format_Grayscale8)

        # 显示到 QGraphicsView
        pixmap = QPixmap.fromImage(q_image)
        scene = QGraphicsScene()
        scene.addPixmap(pixmap)
        self.ui.graphicsView_huidu.setScene(scene)

    # 鼠标滚轮事件
    def wheelEvent(self, event):
        """鼠标滚轮缩放"""
        view = None
        if self.ui.graphicsView_huidu.geometry().contains(self.mapFromGlobal(QtGui.QCursor.pos())):
            view = self.ui.graphicsView_huidu
        elif self.ui.graphicsView_fenge.geometry().contains(self.mapFromGlobal(QtGui.QCursor.pos())):
            view = self.ui.graphicsView_fenge
        elif self.ui.graphicsView_reli.geometry().contains(self.mapFromGlobal(QtGui.QCursor.pos())):
            view = self.ui.graphicsView_reli

        if view:
            if event.angleDelta().y() > 0:  # 向上滚动，放大
                self.zoom_factor *= 1.1
            else:  # 向下滚动，缩小
                self.zoom_factor /= 1.1

            # 应用缩放
            view.resetTransform()
            view.scale(self.zoom_factor, self.zoom_factor)
            print(f"{view.objectName()} Zoom factor: {self.zoom_factor}")

    # 保存分割结果到本地
    def save_segmentation_result(self):
        """保存分割结果图像到本地"""
        print(f"进入保存分割图像的函数")
        # 获取 graphicsView_fenge 中的当前 QPixmap
        pixmap = self.ui.graphicsView_fenge.scene().items()[0].pixmap()

        if pixmap.isNull():
            print("没有可保存的图像")
            return

        # 转换为 QImage
        image = pixmap.toImage()

        # 保存为图像文件
        save_path = QtWidgets.QFileDialog.getSaveFileName(self, "保存分割图像", "", "PNG Files (*.png);;JPEG Files (*.jpg);;TIFF Files (*.tiff)")

        if save_path[0]:
            image.save(save_path[0])
            print(f"分割图像已保存至: {save_path[0]}")
            self.log_message(f"分割图像已保存至: {save_path[0]}")

    # 开始分割模型
    def handle_segmentation(self):
        """处理分割按钮点击事件"""
        # 获取选择的分割模型
        selected_model = self.ui.comboBox_fenge.currentText()
        if selected_model == "UNet2d":
            # 启动分割过程
            # print("开始分割任务...")
            # self.log_message("用户选择的模型是UNet2d")
            self.segment_image_u2d()
        elif selected_model == "UNet3d":
            # 启动分割过程
            # print("开始分割任务...")
            # self.log_message("用户选择的模型是SFFNet")
            self.segment_image_u3d()
        elif selected_model == "WaveNet":
            # 启动分割过程
            # print("开始分割任务...")
            # self.log_message("用户选择的模型是SFFNet")
            self.segment_image_sff()

    #开始进行系列分割任务⭐
    def segment_image_u2d(self):
        """执行图像分割操作"""
        print("开始分割任务...")

        self.log_message("开始分割任务...")
        start_time = time.time()

        # 模型路径
        model_path = "H:\\AAA-PYQT5\\Compare\\unet2d\\best_u2d_model.pth"
        # 1. 加载模型
        model = self.load_model(model_path)
        if not model:
            return

        # 2. 进行分割
        self.ui.progressBar_fg_jindutiao.setValue(10)  # 初始化进度条

        # 选择波段 16:32
        img_data = self.raw_data[:, :, 16:32]

        # 归一化
        img_data = img_data / np.max(img_data)
        self.ui.progressBar_fg_jindutiao.setValue(20)  # 更新进度条
        # 训练时缩放到 128x144
        img_data = cv2.resize(img_data, (144, 128), interpolation=cv2.INTER_LINEAR)
        self.ui.progressBar_fg_jindutiao.setValue(30)  # 更新进度条
        # 调整维度 (C, H, W) -> (1, C, H, W)
        img_data = img_data.transpose((2, 0, 1))[np.newaxis, ...].copy().astype(np.float32)
        self.ui.progressBar_fg_jindutiao.setValue(40)  # 更新进度条
        # 转换为 PyTorch 张量
        img_tensor = torch.from_numpy(img_data).float()

        self.ui.progressBar_fg_jindutiao.setValue(50)  # 更新进度条

        with torch.no_grad():
            # 分割
            output = model(img_tensor)

        # 3. 显示分割结果
        self.ui.progressBar_fg_jindutiao.setValue(80)  # 更新进度条

        # 将输出转化为二值掩模
        output = output.squeeze(0).cpu().numpy()
        print(f"输出形状: {output.shape}")
        segmented = output[1, :, :]  # 选择第二个通道作为目标类别的掩膜

        # 绘制热力图
        fig, ax = plt.subplots(figsize=(6, 6))
        heatmap = ax.imshow(segmented, cmap='jet', interpolation='nearest')
        # plt.colorbar(heatmap, ax=ax)
        plt.axis('off')
        # plt.show()  # 显示热力图
        print(f"已经绘制热力图")
        # 将 Matplotlib 图片转换为 QPixmap
        buf = io.BytesIO()
        plt.savefig(buf, format="png", bbox_inches='tight', pad_inches=0)
        buf.seek(0)
        self.heatmap_pixmap = QPixmap()
        self.heatmap_pixmap.loadFromData(buf.getvalue())

        plt.close(fig)  # 关闭 Matplotlib 图像，防止显示错误

        print(f"已生成热力图")

        # 4. 转换为二值掩膜
        segmented = (segmented > 0.5).astype(np.uint8) * 255
        print(f"已经转换完二值化掩膜了")
        print(f"二值化后的形状: {segmented.shape}")

        # 显示分割结果
        self.display_segmentation_result(segmented)

        self.ui.progressBar_fg_jindutiao.setValue(100)  # 完成
        end_time = time.time()
        elapsed_time = end_time - start_time
        self.log_message(f"分割任务完成，耗时: {elapsed_time:.2f} 秒")
    def segment_image_u3d(self):
        """执行图像分割操作"""
        print("开始分割任务...")

        self.log_message("开始分割任务...")
        start_time = time.time()

        # 模型路径
        model_path = "H:\\AAA-PYQT5\\Compare\\unet3d\\best_u3d_model.pth"

        # 1. 加载模型
        model = self.load_model(model_path)
        if not model:
            return

        # 2. 进行分割
        self.ui.progressBar_fg_jindutiao.setValue(10)  # 初始化进度条

        # 选择波段 16:32
        img_data = self.raw_data[:, :, 16:32]

        # 归一化
        img_data = img_data / np.max(img_data)
        self.ui.progressBar_fg_jindutiao.setValue(20)  # 更新进度条
        # 训练时缩放到 128x144
        img_data = cv2.resize(img_data, (144, 128), interpolation=cv2.INTER_LINEAR)
        self.ui.progressBar_fg_jindutiao.setValue(30)  # 更新进度条
        # 调整维度 (H, W, C) -> (1, 1, C, H, W)
        img_data = img_data.transpose((2, 0, 1))  # (C, H, W)
        img_data = np.expand_dims(img_data, axis=0)  # (1, C, H, W)
        img_data = np.expand_dims(img_data, axis=0)  # (1, 1, C, H, W)
        self.ui.progressBar_fg_jindutiao.setValue(40)  # 更新进度条
        # 转换为 PyTorch 张量
        img_tensor = torch.from_numpy(img_data).float()

        self.ui.progressBar_fg_jindutiao.setValue(50)  # 更新进度条

        with torch.no_grad():
            # 分割
            output = model(img_tensor)

        # 3. 显示分割结果
        self.ui.progressBar_fg_jindutiao.setValue(80)  # 更新进度条

        # 将输出转化为二值掩模
        output = output.squeeze(0).cpu().numpy()
        print(f"输出形状: {output.shape}")
        segmented = output[1, :, :]  # 选择第二个通道作为目标类别的掩膜

        # 绘制热力图
        fig, ax = plt.subplots(figsize=(6, 6))
        heatmap = ax.imshow(segmented, cmap='jet', interpolation='nearest')
        # plt.colorbar(heatmap, ax=ax)
        plt.axis('off')
        # plt.show()  # 显示热力图
        print(f"已经绘制热力图")
        # 将 Matplotlib 图片转换为 QPixmap
        buf = io.BytesIO()
        plt.savefig(buf, format="png", bbox_inches='tight', pad_inches=0)
        buf.seek(0)
        self.heatmap_pixmap = QPixmap()
        self.heatmap_pixmap.loadFromData(buf.getvalue())

        plt.close(fig)  # 关闭 Matplotlib 图像，防止显示错误

        print(f"已生成热力图")

        # 4. 转换为二值掩膜
        segmented = (segmented > 0.5).astype(np.uint8) * 255
        print(f"已经转换完二值化掩膜了")
        print(f"二值化后的形状: {segmented.shape}")

        # 显示分割结果
        self.display_segmentation_result(segmented)

        self.ui.progressBar_fg_jindutiao.setValue(100)  # 完成
        end_time = time.time()
        elapsed_time = end_time - start_time
        self.log_message(f"分割任务完成，耗时: {elapsed_time:.2f} 秒")
    def segment_image_sff(self):
        """执行图像分割操作"""
        print("开始分割任务...")

        self.log_message("开始分割任务...")
        start_time = time.time()

        # 模型路径
        model_path = "H:\\AAA-PYQT5\\Compare\\sff\\best_sff_model.pth"
        # model_path = "H:\\AAA-PYQT5\\Compare\\z_Unet2d_xj\\mdc_best_model.pth"
        # 1. 加载模型
        model = self.load_model(model_path)
        if not model:
            return

        # 2. 进行分割
        self.ui.progressBar_fg_jindutiao.setValue(10)  # 初始化进度条

        # 选择波段 16:32
        img_data = self.raw_data[:, :, 16:32]

        # 归一化
        img_data = img_data / np.max(img_data)
        self.ui.progressBar_fg_jindutiao.setValue(20)  # 更新进度条
        # 训练时缩放到 128x144
        img_data = cv2.resize(img_data, (144, 128), interpolation=cv2.INTER_LINEAR)
        self.ui.progressBar_fg_jindutiao.setValue(30)  # 更新进度条
        # 调整维度 (C, H, W) -> (1, C, H, W)
        img_data = img_data.transpose((2, 0, 1))[np.newaxis, ...].copy().astype(np.float32)
        self.ui.progressBar_fg_jindutiao.setValue(40)  # 更新进度条
        # 转换为 PyTorch 张量
        img_tensor = torch.from_numpy(img_data).float()

        self.ui.progressBar_fg_jindutiao.setValue(50)  # 更新进度条

        with torch.no_grad():
            # 分割
            output = model(img_tensor)

        # 3. 显示分割结果
        self.ui.progressBar_fg_jindutiao.setValue(80)  # 更新进度条

        # 将输出转化为二值掩模
        output = output.squeeze(0).cpu().numpy()
        print(f"输出形状: {output.shape}")
        segmented = output[1, :, :]  # 选择第二个通道作为目标类别的掩膜

        # 绘制热力图
        fig, ax = plt.subplots(figsize=(6, 6))
        heatmap = ax.imshow(segmented, cmap='jet', interpolation='nearest')
        # plt.colorbar(heatmap, ax=ax)
        plt.axis('off')
        # plt.show()  # 显示热力图
        print(f"已经绘制热力图")
        # 将 Matplotlib 图片转换为 QPixmap
        buf = io.BytesIO()
        plt.savefig(buf, format="png", bbox_inches='tight', pad_inches=0)
        buf.seek(0)
        self.heatmap_pixmap = QPixmap()
        self.heatmap_pixmap.loadFromData(buf.getvalue())

        plt.close(fig)  # 关闭 Matplotlib 图像，防止显示错误

        print(f"已生成热力图")

        # 4. 转换为二值掩膜
        segmented = (segmented > 0.5).astype(np.uint8) * 255
        print(f"已经转换完二值化掩膜了")
        print(f"二值化后的形状: {segmented.shape}")

        # 显示分割结果
        self.display_segmentation_result(segmented)

        self.ui.progressBar_fg_jindutiao.setValue(100)  # 完成
        end_time = time.time()
        elapsed_time = end_time - start_time
        self.log_message(f"分割任务完成，耗时: {elapsed_time:.2f} 秒")

    # 加载模型
    def load_model(self, model_path):
        """加载模型"""
        print(f"已经进入加载模型函数")
        try:
            # 加载整个模型，包括结构和权重
            print(f"正在加载模型: {model_path}")
            model = torch.load(model_path, weights_only=False, map_location=torch.device('cpu'))
            model.eval()  # 设置为推理模式
            print("模型加载成功.")
            return model
        except Exception as e:
            print(f"加载模型时出错: {e}")
            return None

    # 展示分割图像
    def display_segmentation_result(self, segmented):
        """更新 segmentation mask"""
        self.segmented_mask = segmented  # 存储分割结果
        print("分割结果已更新")
        """将分割结果显示在 graphicsView_fenge"""
        print(f"进入展示分割图像的函数")
        height, width = segmented.shape

        # 转换为 QImage
        q_image = QImage(segmented.data, width, height, width, QImage.Format_Grayscale8)

        # 显示到 QGraphicsView
        pixmap = QPixmap.fromImage(q_image)
        scene = QGraphicsScene()
        scene.addPixmap(pixmap)
        self.ui.graphicsView_fenge.setScene(scene)

    # 展示热力图
    def display_heatmap(self):
        """在 graphicsView_reli 中显示热力图"""
        if hasattr(self, 'heatmap_pixmap') and not self.heatmap_pixmap.isNull():
            scene = QGraphicsScene()
            scene.addPixmap(self.heatmap_pixmap)
            self.ui.graphicsView_reli.setScene(scene)
            self.ui.graphicsView_reli.fitInView(scene.itemsBoundingRect(), QtCore.Qt.KeepAspectRatio)
            print("热力图已显示在 graphicsView_reli")

    # 保存热力图
    def save_heatmap(self):
        """保存 graphicsView_reli 显示的热力图到本地"""
        if hasattr(self, 'heatmap_pixmap') and not self.heatmap_pixmap.isNull():
            save_path, _ = QtWidgets.QFileDialog.getSaveFileName(
                self, "保存热力图", "", "PNG Image (*.png);;JPEG Image (*.jpg);;All Files (*)"
            )
            if save_path:
                self.heatmap_pixmap.save(save_path)
                print(f"热力图已保存至: {save_path}")
                self.log_message(f"热力图已保存至: {save_path}")

    # 选择标准文件
    def select_mask_file(self):
        """用户选择人工标注的掩膜文件"""
        options = QFileDialog.Options()
        file_path, _ = QFileDialog.getOpenFileName(self, "选择掩膜文件", "",
                                                   "Image Files (*.png *.tiff *.jpg *.jpeg);;All Files (*)",
                                                   options=options)
        if file_path:
            self.mask_path = file_path
            self.ui.lineEdit_mask.setText(file_path)
            print(f"用户选择的掩膜文件: {file_path}")
            self.log_message(f"用户选择的掩膜文件: {file_path}")

    # 读取人工标注
    def upload_mask_file(self):
        """读取人工标注掩膜，并计算分割评估指标"""
        if not self.mask_path:
            print("请先选择掩膜文件！")
            return

        # 读取用户上传的人工标注掩膜
        gt_mask = cv2.imread(self.mask_path, cv2.IMREAD_GRAYSCALE)
        gt_mask = cv2.resize(gt_mask, (144, 128), interpolation=cv2.INTER_LINEAR)
        if gt_mask is None:
            print("无法读取掩膜文件，请检查格式！")
            return

        # 归一化到二值掩膜 (0 or 255)
        gt_mask = (gt_mask > 127).astype(np.uint8) * 255

        # 读取 segment_image 计算得到的 mask
        segmented = self.segmented_mask  # 假设 self.segmented_mask 存储了分割结果

        if segmented.shape != gt_mask.shape:
            print(f"掩膜尺寸不匹配！预测掩膜: {segmented.shape}, GT 掩膜: {gt_mask.shape}")
            return

        # 计算评估指标
        dice, iou, precision, recall, accuracy = self.calculate_metrics(segmented, gt_mask)

        # 打印计算结果
        print(f"Mean Dice: {dice:.4f}")
        print(f"Mean IoU: {iou:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall: {recall:.4f}")
        print(f"Accuracy: {accuracy:.4f}")
        self.log_message("评估指标计算结果：")
        self.log_message(f"Mean Dice: {dice:.4f}")
        self.log_message(f"Mean IoU: {iou:.4f}")
        self.log_message(f"Precision: {precision:.4f}")
        self.log_message(f"Recall: {recall:.4f}")
        self.log_message(f"Accuracy: {accuracy:.4f}")

    # 计算五项参数
    def calculate_metrics(self, pred_mask, gt_mask):
        """计算 Dice, IoU, Precision, Recall, Accuracy"""
        pred_mask = pred_mask.flatten() // 255  # 归一化到 {0,1}
        gt_mask = gt_mask.flatten() // 255

        intersection = np.sum(pred_mask * gt_mask)
        union = np.sum(pred_mask) + np.sum(gt_mask)

        dice = (2 * intersection) / (union + 1e-6)
        iou = intersection / (union - intersection + 1e-6)

        tp = np.sum(pred_mask * gt_mask)
        fp = np.sum(pred_mask) - tp
        fn = np.sum(gt_mask) - tp
        tn = len(pred_mask) - tp - fp - fn

        precision = tp / (tp + fp + 1e-6)
        recall = tp / (tp + fn + 1e-6)
        accuracy = (tp + tn) / (tp + tn + fp + fn + 1e-6)

        return dice, iou, precision, recall, accuracy

class Ui_MainWindow(object):
    def setupUi(self, MainWindow):
        MainWindow.setObjectName("MainWindow")
        MainWindow.resize(1600, 1150)
        self.centralwidget = QtWidgets.QWidget(MainWindow)
        self.centralwidget.setObjectName("centralwidget")
        self.gridLayout = QtWidgets.QGridLayout(self.centralwidget)
        self.gridLayout.setContentsMargins(0, 0, 0, 0)
        self.gridLayout.setSpacing(0)
        self.gridLayout.setObjectName("gridLayout")
        self.frame_huidu = QtWidgets.QFrame(self.centralwidget)
        self.frame_huidu.setFrameShape(QtWidgets.QFrame.StyledPanel)
        self.frame_huidu.setFrameShadow(QtWidgets.QFrame.Raised)
        self.frame_huidu.setObjectName("frame_huidu")
        self.gridLayout_2 = QtWidgets.QGridLayout(self.frame_huidu)
        self.gridLayout_2.setObjectName("gridLayout_2")
        self.pushButton_fenge = QtWidgets.QPushButton(self.frame_huidu)
        self.pushButton_fenge.setObjectName("pushButton_fenge")
        self.gridLayout_2.addWidget(self.pushButton_fenge, 4, 1, 1, 1)
        self.pushButton_reli_baocun = QtWidgets.QPushButton(self.frame_huidu)
        self.pushButton_reli_baocun.setObjectName("pushButton_reli_baocun")
        self.gridLayout_2.addWidget(self.pushButton_reli_baocun, 5, 3, 1, 1)
        self.graphicsView_reli = QtWidgets.QGraphicsView(self.frame_huidu)
        self.graphicsView_reli.setObjectName("graphicsView_reli")
        self.gridLayout_2.addWidget(self.graphicsView_reli, 3, 3, 1, 1)
        self.comboBox_fenge = QtWidgets.QComboBox(self.frame_huidu)
        self.comboBox_fenge.setObjectName("comboBox_fenge")
        self.gridLayout_2.addWidget(self.comboBox_fenge, 1, 1, 1, 1)
        self.graphicsView_huidu = QtWidgets.QGraphicsView(self.frame_huidu)
        self.graphicsView_huidu.setObjectName("graphicsView_huidu")
        self.gridLayout_2.addWidget(self.graphicsView_huidu, 3, 0, 1, 1)
        self.label_huidu = QtWidgets.QLabel(self.frame_huidu)
        self.label_huidu.setObjectName("label_huidu")
        self.gridLayout_2.addWidget(self.label_huidu, 0, 0, 1, 1)
        # 添加 "UNet2d" 和 "SFFNet" 选项
        self.comboBox_fenge.addItems(["UNet2d", "WaveNet", "UNet3d"])
        self.gridLayout_2.addWidget(self.comboBox_fenge, 1, 1, 1, 1)
        self.label_reli = QtWidgets.QLabel(self.frame_huidu)
        self.label_reli.setObjectName("label_reli")
        self.gridLayout_2.addWidget(self.label_reli, 0, 3, 1, 1)
        self.comboBox_huidu = QtWidgets.QComboBox(self.frame_huidu)
        self.comboBox_huidu.setObjectName("comboBox_huidu")
        self.gridLayout_2.addWidget(self.comboBox_huidu, 1, 0, 1, 1)
        self.graphicsView_fenge = QtWidgets.QGraphicsView(self.frame_huidu)
        self.graphicsView_fenge.setObjectName("graphicsView_fenge")
        self.gridLayout_2.addWidget(self.graphicsView_fenge, 3, 1, 1, 1)
        self.textEdit_fenge = QtWidgets.QTextEdit(self.frame_huidu)
        self.textEdit_fenge.setObjectName("textEdit_fenge")
        self.gridLayout_2.addWidget(self.textEdit_fenge, 11, 0, 1, 4)
        self.pushButton_fenge_baocun = QtWidgets.QPushButton(self.frame_huidu)
        self.pushButton_fenge_baocun.setObjectName("pushButton_fenge_baocun")
        self.gridLayout_2.addWidget(self.pushButton_fenge_baocun, 5, 1, 1, 1)
        self.progressBar_fg_jindutiao = QtWidgets.QProgressBar(self.frame_huidu)
        self.progressBar_fg_jindutiao.setProperty("value", 0)
        self.progressBar_fg_jindutiao.setObjectName("progressBar_fg_jindutiao")
        self.gridLayout_2.addWidget(self.progressBar_fg_jindutiao, 4, 0, 1, 1)
        self.lineEdit_mask = QtWidgets.QLineEdit(self.frame_huidu)
        self.lineEdit_mask.setObjectName("lineEdit_mask")
        self.gridLayout_2.addWidget(self.lineEdit_mask, 8, 0, 1, 2)
        self.label_fenge = QtWidgets.QLabel(self.frame_huidu)
        self.label_fenge.setObjectName("label_fenge")
        self.gridLayout_2.addWidget(self.label_fenge, 0, 1, 1, 1)
        self.pushButton_reli = QtWidgets.QPushButton(self.frame_huidu)
        self.pushButton_reli.setObjectName("pushButton_reli")
        self.gridLayout_2.addWidget(self.pushButton_reli, 4, 3, 1, 1)
        self.pushButton_mask = QtWidgets.QPushButton(self.frame_huidu)
        self.pushButton_mask.setObjectName("pushButton_mask")
        self.gridLayout_2.addWidget(self.pushButton_mask, 8, 3, 1, 1)
        self.label_mask = QtWidgets.QLabel(self.frame_huidu)
        self.label_mask.setObjectName("label_mask")
        self.gridLayout_2.addWidget(self.label_mask, 6, 0, 1, 1)
        self.pushButton_baogao = QtWidgets.QPushButton(self.frame_huidu)
        self.pushButton_baogao.setObjectName("pushButton_baogao")
        self.gridLayout_2.addWidget(self.pushButton_baogao, 12, 1, 1, 1)
        self.pushButton_shangchuan = QtWidgets.QPushButton(self.frame_huidu)
        self.pushButton_shangchuan.setObjectName("pushButton_shangchuan")
        self.gridLayout_2.addWidget(self.pushButton_shangchuan, 9, 3, 1, 1)
        self.gridLayout.addWidget(self.frame_huidu, 0, 0, 1, 1)
        MainWindow.setCentralWidget(self.centralwidget)
        self.statusbar = QtWidgets.QStatusBar(MainWindow)
        self.statusbar.setObjectName("statusbar")
        MainWindow.setStatusBar(self.statusbar)

        self.retranslateUi(MainWindow)
        QtCore.QMetaObject.connectSlotsByName(MainWindow)

    def retranslateUi(self, MainWindow):
        _translate = QtCore.QCoreApplication.translate
        MainWindow.setWindowTitle(_translate("MainWindow", "MainWindow"))
        self.pushButton_fenge.setText(_translate("MainWindow", "分割"))
        self.pushButton_reli_baocun.setText(_translate("MainWindow", "保存热力图"))
        self.label_huidu.setText(_translate("MainWindow", "单波段灰度图像"))
        self.label_reli.setText(_translate("MainWindow", "热力图"))
        self.pushButton_fenge_baocun.setText(_translate("MainWindow", "保存分割结果"))
        self.label_fenge.setText(_translate("MainWindow", "模型选择"))
        self.pushButton_reli.setText(_translate("MainWindow", "生成热力图"))
        self.pushButton_mask.setText(_translate("MainWindow", "选择文件"))
        self.label_mask.setText(_translate("MainWindow", "上传人工标注图像计算分割参数："))
        self.pushButton_baogao.setText(_translate("MainWindow", "下载报告"))
        self.pushButton_shangchuan.setText(_translate("MainWindow", "上传"))

def main():
    app = QApplication(sys.argv)
    window = MyMainWindow()  # 创建主窗口
    window.show()  # 显示窗口
    sys.exit(app.exec_())  # 进入主事件循环
if __name__ == "__main__":
    main()