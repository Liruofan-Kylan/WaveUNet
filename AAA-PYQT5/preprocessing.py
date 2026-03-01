import numpy as np
import matplotlib.pyplot as plt
import sys
from PyQt5.QtWidgets import QApplication, QMainWindow, QAction, QMenu, QMenuBar, QFileDialog, QGraphicsScene
from PyQt5.QtWidgets import QDialog, QGraphicsView, QGraphicsScene, QLabel, QVBoxLayout, QGraphicsRectItem, QMessageBox
from PyQt5 import QtCore, QtGui, QtWidgets
from PyQt5.QtGui import QImage, QPixmap, QPainter, QPen, QDesktopServices
from PyQt5.QtCore import pyqtSignal, QObject

class MyMainWindow(QtWidgets.QMainWindow):

    # 定义信号
    data_signal = pyqtSignal(np.ndarray, np.ndarray)

    def __init__(self):
        super().__init__()
        self.ui = Ui_MainWindow_preprocessing()
        self.ui.setupUi(self)

        # 选择空白raw
        self.ui.pushButton_raw.clicked.connect(self.select_raw_file)
        # 选择空白hdr
        self.ui.pushButton_hdr.clicked.connect(self.select_hdr_file)
        # 上传空白图像数据
        self.ui.pushButton_chuli.clicked.connect(self.upload_data)
        # 光谱校准
        self.ui.pushButton_guangpujiaozhun.clicked.connect(self.spectrum_calibration)
        # 生成图像
        self.ui.pushButton_shengcheng.clicked.connect(self.generate_rgb_image)
        # 连接“替换”按钮的点击事件
        self.ui.pushButton_tihuan.clicked.connect(self.on_tihuan_clicked)

        # 新增属性存储数据
        self.hdr_data = None  # 主窗口传过来的HDR数据
        self.raw_data = None  # 主窗口传过来的RAW数据
        self.raw_file_path = None
        self.hdr_file_path = None

        # 新增属性存储上传的raw和hdr数据
        self.raw_white = None  # 上传的RAW数据
        self.hdr_white = None  # 上传的HDR数据

        # 存储已选择的波段
        self.selected_bands = []

        # 存储数据
        self.rgb_preprocessing_data = None
        self.calibrated_data = None

    # 接收主窗口的hdr和raw数据
    def set_data(self, hdr_data, raw_data):
        """接收 HDR 和 RAW 数据"""
        self.hdr_data = hdr_data
        self.raw_data = raw_data
        print("预处理窗口收到 HDR 数据:", hdr_data)
        print("预处理窗口收到 RAW 数据:", raw_data.shape)

        # 在textEdit中追加接收到的数据
        if self.hdr_data is not None and self.raw_data is not None:
            self.ui.textEdit.append("\n-----------------------------\n")
            self.ui.textEdit.append("从主窗口传来的信息：")  # 追加横线分隔
            hdr_info_str = f"接收到的HDR数据：\n{self.hdr_data}"
            raw_info_str = f"接收到的RAW数据形状：{self.raw_data.shape}"
            self.ui.textEdit.append(f"{hdr_info_str}\n\n{raw_info_str}")  # 使用 append() 追加文本
            self.ui.textEdit.append("\n-----------------------------\n")  # 追加横线分隔
        else:
            self.ui.textEdit.append("未接收到有效的 HDR 或 RAW 数据！")

    # 选择空白raw文件
    def select_raw_file(self):
        """选择 .raw 文件"""
        options = QFileDialog.Options()
        file_path, _ = QFileDialog.getOpenFileName(self, "选择 RAW 文件", "", "RAW Files (*.raw);;All Files (*)", options=options)
        if file_path:
            self.ui.lineEdit_raw.setText(file_path)
            self.raw_file_path = file_path  # 存储路径

    # 选择空白hdr文件
    def select_hdr_file(self):
        """选择 .hdr 文件"""
        options = QFileDialog.Options()
        file_path, _ = QFileDialog.getOpenFileName(self, "选择 HDR 文件", "", "HDR Files (*.hdr);;All Files (*)", options=options)
        if file_path:
            self.ui.lineEdit_hdr.setText(file_path)
            self.hdr_file_path = file_path  # 存储路径

    # 上传数据并显示文件信息
    def upload_data(self):
        """读取 RAW 和 HDR 文件，显示其基本信息"""
        if not self.raw_file_path or not self.hdr_file_path:
            QMessageBox.warning(self, "错误", "请先选择 RAW 和 HDR 文件")
            return

        # 解析 HDR 文件，获取光谱信息
        hdr_info = self.parse_hdr_file(self.hdr_file_path)

        # 使用 HDR 文件的元数据读取 RAW 文件
        if hdr_info:
            print(f"HDR 文件信息: {hdr_info}")
            samples, lines, bands, data_type = hdr_info
            raw_data = self.read_raw_file(self.raw_file_path, samples, lines, bands, data_type)

            # 输出 HDR 信息到 textEdit，追加展示信息
            hdr_info_str = f"空白图像HDR文件信息：\n行: {lines}\n列: {samples}\n波段: {bands}\n数据类型: {data_type}"
            self.ui.textEdit.append(hdr_info_str)  # 使用 append() 追加文本

            # 输出 RAW 数据读取情况，继续追加信息
            if raw_data is not None:
                self.raw_white = raw_data  # 存储上传的raw数据
                self.ui.textEdit.append(f"\n空白图像RAW文件读取成功！")
            else:
                self.ui.textEdit.append("\n空白图像RAW 文件读取失败！")

            # 确保 hdr_white 被正确赋值
            self.hdr_white = hdr_info  # 在这里为 hdr_white 赋值

            # 生成波段树
            self.create_band_tree(bands)

            # 添加分隔线文本
            self.ui.textEdit.append("\n-----------------------------\n")  # 追加横线分隔
        else:
            self.ui.textEdit.append("HDR 文件解析失败！")  # 使用 append() 追加失败信息

    # 解析hdr空白
    def parse_hdr_file(self, hdr_file_path):
        """解析 .hdr 文件，提取图像的元数据"""
        hdr_info = None
        try:
            with open(hdr_file_path, 'r') as file:
                lines = file.readlines()
                samples, lines_count, bands = None, None, None
                data_type = None

                for line in lines:
                    if 'samples' in line:
                        samples = int(line.split('=')[1].strip())
                    elif 'lines' in line:
                        lines_count = int(line.split('=')[1].strip())
                    elif 'bands' in line:
                        bands = int(line.split('=')[1].strip())
                    elif 'data type' in line:
                        data_type = int(line.split('=')[1].strip())  # 可能是 4 或 12 等类型

                if samples and lines_count and bands and data_type:
                    hdr_info = (samples, lines_count, bands, data_type)
        except Exception as e:
            print(f"解析 HDR 文件失败: {e}")

        return hdr_info

    # 解析raw空白
    def read_raw_file(self, raw_file_path, samples, lines, bands, data_type):
        """读取 RAW 文件的数据"""
        try:
            # 确定每个像素数据的字节大小，根据数据类型（例如 4 或 12）
            if data_type == 4:
                dtype = np.float32  # 例如 4 字节类型
            elif data_type == 12:
                dtype = np.uint16  # 例如 12 位类型
            else:
                raise ValueError(f"不支持的数据类型: {data_type}")

            # 计算总的元素个数
            total_pixels = samples * lines * bands

            # 读取文件内容并将其转换为 numpy 数组
            raw_data = np.fromfile(raw_file_path, dtype=dtype, count=total_pixels)

            # 将数据重新排列为 (lines, samples, bands) 形状
            raw_data = raw_data.reshape((lines, samples, bands))

            return raw_data
        except Exception as e:
            print(f"读取 RAW 文件失败: {e}")
            return None

    # 光谱校准⭐
    def spectrum_calibration(self):
        """光谱校准"""
        if self.raw_white is None or self.raw_data is None:
            QMessageBox.warning(self, "错误", "请确保所有数据已经上传！")
            return
        print(f"raw_white: {self.raw_white}, hdr_white: {self.hdr_white}")
        print(f"raw_data: {self.raw_data}, hdr_data: {self.hdr_data}")

        # 获取数据维度
        lines, samples, bands = self.raw_data.shape
        lines_white, samples_white, bands_white = self.raw_white.shape

        # 确保 raw_white 和 raw_data 的维度匹配
        if lines != lines_white or samples != samples_white or bands != bands_white:
            QMessageBox.warning(self, "错误", "目标图像和空白图像的维度不匹配！")
            return

        # 校准进度更新器
        total_steps = lines * samples  # 处理的像素数
        current_step = 0

        # 初始化进度条
        self.ui.progressBar_jindutiao.setValue(0)
        self.ui.textEdit.append("开始光谱校准...")

        # 先将原图与空白图像相乘
        processed_data = self.raw_data * self.raw_white

        # 然后计算吸光度，原图除以空白图像
        with np.errstate(divide='ignore', invalid='ignore'):  # 忽略除零错误
            absorbance = processed_data / self.raw_white

        # 打印吸光度的最大最小值，调试用
        absorbance_min = absorbance.min(axis=(0, 1), keepdims=True)
        absorbance_max = absorbance.max(axis=(0, 1), keepdims=True)
        print(f"吸光度的最小值: {absorbance_min}, 最大值: {absorbance_max}")

        # 对数归一化：避免归一化时压缩过多，先进行对数处理
        absorbance_log = np.log(absorbance - absorbance.min() + 1e-10)  # 可能需要调整平移量
        absorbance_min = absorbance_log.min(axis=(0, 1), keepdims=True)
        absorbance_max = absorbance_log.max(axis=(0, 1), keepdims=True)

        print(f"对数变换后的最小值: {absorbance_min}, 最大值: {absorbance_max}")

        # 归一化到 [0, 255] 范围
        normalized_absorbance = (absorbance_log - absorbance_min) / (absorbance_max - absorbance_min) * 255

        # 打印归一化后的最大最小值，调试用
        normalized_min = normalized_absorbance.min(axis=(0, 1), keepdims=True)
        normalized_max = normalized_absorbance.max(axis=(0, 1), keepdims=True)
        print(f"归一化后的最小值: {normalized_min}, 最大值: {normalized_max}")

        # 将结果存储到校准后的数据中
        self.calibrated_data = normalized_absorbance.astype(np.float32)

        # 完成校准
        self.ui.progressBar_jindutiao.setValue(100)
        self.ui.textEdit.append("光谱校准完成！")
        self.ui.textEdit.append("\n-----------------------------\n")

        # 打印校准结果信息到文本框
        self.ui.textEdit.append("校准后的数据已经生成。")
        self.ui.textEdit.append("\n-----------------------------\n")

        # 更新进度条显示
        for i in range(0, total_steps, 500):  # 每500个像素更新一次进度
            current_step += 500
            self.ui.progressBar_jindutiao.setValue(int((current_step / total_steps) * 100))
            QApplication.processEvents()

        # 确保进度条最终显示100%
        self.ui.progressBar_jindutiao.setValue(100)

    # 创建波段树
    def create_band_tree(self, band_count):
        model = QtGui.QStandardItemModel()
        root_node = QtGui.QStandardItem("波段选择")  # 根节点
        model.appendRow(root_node)

        for i in range(band_count):
            band_item = QtGui.QStandardItem(f"波段 {i + 1}")
            band_item.setCheckable(True)
            root_node.appendRow(band_item)

        self.ui.treeView_xuanze.setModel(model)
        self.ui.treeView_xuanze.expandAll()
        self.ui.treeView_xuanze.clicked.connect(self.handle_band_selection)

    # 选择波段
    def handle_band_selection(self, index):
        item = self.ui.treeView_xuanze.model().itemFromIndex(index)  # 获取点击的项
        if item is None or not item.isCheckable():
            return

        band_name = item.text()

        # 如果当前波段是选中的状态
        if item.checkState() == QtCore.Qt.Checked:
            if len(self.selected_bands) < 3:
                # 将该波段加入已选择列表
                self.selected_bands.append(band_name)
                self.update_band_colors()  # 更新波段颜色
            else:
                item.setCheckState(QtCore.Qt.Unchecked)  # 选择的波段已满，取消选中
                QtWidgets.QMessageBox.warning(self, "提示", "最多只能选择三个波段作为RGB通道")
        else:
            # 取消选择时移除通道
            if band_name in self.selected_bands:
                self.selected_bands.remove(band_name)
                self.update_band_colors()  # 更新波段颜色

    # 更新颜色
    def update_band_colors(self):
        # 清除所有已选择的波段颜色
        model = self.ui.treeView_xuanze.model()
        root_node = model.item(0)  # 获取根节点
        for row in range(root_node.rowCount()):
            band_item = root_node.child(row)
            band_item.setBackground(QtGui.QColor(255, 255, 255))  # 恢复为白色背景

        # 分配新的颜色给选中的波段
        for i, band_name in enumerate(self.selected_bands):
            model = self.ui.treeView_xuanze.model()
            root_node = model.item(0)
            for row in range(root_node.rowCount()):
                band_item = root_node.child(row)
                if band_item.text() == band_name:
                    if i == 0:
                        band_item.setBackground(QtGui.QColor(255, 0, 0))  # 红色通道
                    elif i == 1:
                        band_item.setBackground(QtGui.QColor(0, 255, 0))  # 绿色通道
                    elif i == 2:
                        band_item.setBackground(QtGui.QColor(0, 0, 255))  # 蓝色通道
                    break

    # 生成RGB图像
    def generate_rgb_image(self):
        if len(self.selected_bands) != 3:
            QtWidgets.QMessageBox.warning(self, "Error", "请选中三个波段用于生成RGB图像")
            return

        # 检查校准数据是否存在
        if hasattr(self, 'calibrated_data') and self.calibrated_data is not None and self.calibrated_data.size > 0:
            width = self.hdr_data['width']
            height = self.hdr_data['height']
            band_count = self.hdr_data['bands']

            band_indices = [int(band.split()[-1]) - 1 for band in self.selected_bands]

            self.rgb_preprocessing_data = np.zeros((height, width, 3), dtype=np.uint8)

            red_band = self.calibrated_data[:, :, band_indices[0]]
            green_band = self.calibrated_data[:, :, band_indices[1]]
            blue_band = self.calibrated_data[:, :, band_indices[2]]

            # 对每个波段的数据进行归一化到 [0, 255]
            self.rgb_preprocessing_data[:, :, 0] = np.clip(
                (red_band - red_band.min()) / (red_band.max() - red_band.min()) * 255, 0, 255).astype(np.uint8)
            self.rgb_preprocessing_data[:, :, 1] = np.clip(
                (green_band - green_band.min()) / (green_band.max() - green_band.min()) * 255, 0, 255).astype(np.uint8)
            self.rgb_preprocessing_data[:, :, 2] = np.clip(
                (blue_band - blue_band.min()) / (blue_band.max() - blue_band.min()) * 255, 0, 255).astype(np.uint8)

            # 显示图像
            self.show_image(self.rgb_preprocessing_data)
        else:
            QtWidgets.QMessageBox.warning(self, "Error", "请确保已完成光谱校准并上传正确的文件")

    # 显示RGB图像
    def show_image(self, rgb_image):
        # 将numpy图像转换为QImage
        height, width, channel = rgb_image.shape
        bytes_per_line = 3 * width
        q_image = QImage(rgb_image.data, width, height, bytes_per_line, QImage.Format_RGB888)

        # 转换为 QPixmap 以便在 QGraphicsView 中显示
        pixmap = QPixmap.fromImage(q_image)

        # 创建 QGraphicsScene
        scene = QGraphicsScene()
        scene.addPixmap(pixmap)

        # 设置场景到 graphicsView_preprocessing
        self.ui.graphicsView_preprocessing.setScene(scene)

        # 调整视图大小适应图像
        self.ui.graphicsView_preprocessing.setRenderHint(QPainter.Antialiasing)
        self.ui.graphicsView_preprocessing.fitInView(scene.sceneRect(), QtCore.Qt.KeepAspectRatio)

        # 使用matplotlib展示图像
        # self.display_with_matplotlib(rgb_image)

    # 在控制台显示RGB图像
    def display_with_matplotlib(self, rgb_image):
        """使用matplotlib在控制台显示图像"""
        plt.figure(figsize=(8, 8))
        plt.imshow(rgb_image)
        plt.axis('off')  # 关闭坐标轴
        plt.show()

    # 替换图像传给主窗口
    def on_tihuan_clicked(self):
        """点击替换按钮时，发送图像和光谱数据"""
        # 发送信号，将rgb图像数据和光谱数据传递给主窗口
        self.data_signal.emit(self.rgb_preprocessing_data, self.calibrated_data)


class Ui_MainWindow_preprocessing(object):
    def setupUi(self, MainWindow_preprocessing):
        MainWindow_preprocessing.setObjectName("MainWindow_preprocessing")
        MainWindow_preprocessing.resize(615, 1073)
        self.centralwidget = QtWidgets.QWidget(MainWindow_preprocessing)
        self.centralwidget.setObjectName("centralwidget")
        self.gridLayout = QtWidgets.QGridLayout(self.centralwidget)
        self.gridLayout.setContentsMargins(0, 0, 0, 0)
        self.gridLayout.setSpacing(0)
        self.gridLayout.setObjectName("gridLayout")
        self.frame = QtWidgets.QFrame(self.centralwidget)
        self.frame.setFrameShape(QtWidgets.QFrame.StyledPanel)
        self.frame.setFrameShadow(QtWidgets.QFrame.Raised)
        self.frame.setObjectName("frame")
        self.gridLayout_2 = QtWidgets.QGridLayout(self.frame)
        self.gridLayout_2.setObjectName("gridLayout_2")
        # 生成预处理的图像标签
        self.label_shengcheng = QtWidgets.QLabel(self.frame)
        self.label_shengcheng.setObjectName("label_shengcheng")
        self.gridLayout_2.addWidget(self.label_shengcheng, 12, 0, 1, 1)
        # 上传raw
        self.pushButton_raw = QtWidgets.QPushButton(self.frame)
        self.pushButton_raw.setObjectName("pushButton_raw")
        self.gridLayout_2.addWidget(self.pushButton_raw, 0, 2, 1, 1)
        # 预处理图片
        self.graphicsView_preprocessing = QtWidgets.QGraphicsView(self.frame)
        self.graphicsView_preprocessing.setObjectName("graphicsView_preprocessing")
        self.gridLayout_2.addWidget(self.graphicsView_preprocessing, 13, 0, 1, 3)
        # 选择hdr按钮
        self.pushButton_hdr = QtWidgets.QPushButton(self.frame)
        self.pushButton_hdr.setObjectName("pushButton_hdr")
        self.gridLayout_2.addWidget(self.pushButton_hdr, 1, 2, 1, 1)
        # 光谱校准按钮
        self.pushButton_guangpujiaozhun = QtWidgets.QPushButton(self.frame)
        self.pushButton_guangpujiaozhun.setObjectName("pushButton_guangpujiaozhun")
        self.gridLayout_2.addWidget(self.pushButton_guangpujiaozhun, 5, 0, 1, 3)
        # hdr地址框
        self.lineEdit_hdr = QtWidgets.QLineEdit(self.frame)
        self.lineEdit_hdr.setObjectName("lineEdit_hdr")
        self.gridLayout_2.addWidget(self.lineEdit_hdr, 1, 0, 1, 1)
        # 选择波段树
        self.treeView_xuanze = QtWidgets.QTreeView(self.frame)
        self.treeView_xuanze.setObjectName("treeView_xuanze")
        self.gridLayout_2.addWidget(self.treeView_xuanze, 10, 0, 1, 3)
        # raw地址框
        self.lineEdit_raw = QtWidgets.QLineEdit(self.frame)
        self.lineEdit_raw.setObjectName("lineEdit_raw")
        self.gridLayout_2.addWidget(self.lineEdit_raw, 0, 0, 1, 1)
        # 上传按钮
        self.pushButton_chuli = QtWidgets.QPushButton(self.frame)
        self.pushButton_chuli.setObjectName("pushButton_chuli")
        self.gridLayout_2.addWidget(self.pushButton_chuli, 2, 2, 1, 1)
        # 替换按钮
        self.pushButton_tihuan = QtWidgets.QPushButton(self.frame)
        self.pushButton_tihuan.setObjectName("pushButton_tihuan")
        self.gridLayout_2.addWidget(self.pushButton_tihuan, 4, 0, 1, 2)
        # 进度条
        self.progressBar_jindutiao = QtWidgets.QProgressBar(self.frame)
        self.progressBar_jindutiao.setProperty("value", 0)
        self.progressBar_jindutiao.setObjectName("progressBar_jindutiao")
        self.gridLayout_2.addWidget(self.progressBar_jindutiao, 6, 0, 1, 3)
        # 选择波段标签
        self.gridLayout_2.addWidget(self.pushButton_tihuan, 14, 0, 1, 3)
        self.label_xuanze = QtWidgets.QLabel(self.frame)
        self.label_xuanze.setObjectName("label_xuanze")
        self.gridLayout_2.addWidget(self.label_xuanze, 9, 0, 1, 1)
        # 生成图像按钮
        self.pushButton_shengcheng = QtWidgets.QPushButton(self.frame)
        self.pushButton_shengcheng.setObjectName("pushButton_shengcheng")
        self.gridLayout_2.addWidget(self.pushButton_shengcheng, 11, 2, 1, 1)
        # 上传后显示信息框
        self.textEdit = QtWidgets.QTextEdit(self.frame)
        self.textEdit.setObjectName("textEdit")
        self.gridLayout_2.addWidget(self.textEdit, 4, 0, 1, 3)
        self.gridLayout.addWidget(self.frame, 0, 0, 1, 1)
        MainWindow_preprocessing.setCentralWidget(self.centralwidget)
        self.statusbar = QtWidgets.QStatusBar(MainWindow_preprocessing)
        self.statusbar.setObjectName("statusbar")
        MainWindow_preprocessing.setStatusBar(self.statusbar)

        self.retranslateUi(MainWindow_preprocessing)
        QtCore.QMetaObject.connectSlotsByName(MainWindow_preprocessing)

    def retranslateUi(self, MainWindow_preprocessing):
        _translate = QtCore.QCoreApplication.translate
        MainWindow_preprocessing.setWindowTitle(_translate("MainWindow_preprocessing", "预处理-空白图像校准"))
        self.label_shengcheng.setText(_translate("MainWindow_preprocessing", "预处理后的图像："))
        self.pushButton_raw.setText(_translate("MainWindow_preprocessing", "选择.raw文件"))
        self.pushButton_hdr.setText(_translate("MainWindow_preprocessing", "选择.hdr文件"))
        self.pushButton_guangpujiaozhun.setText(_translate("MainWindow_preprocessing", "光谱校准"))
        self.pushButton_chuli.setText(_translate("MainWindow_preprocessing", "上传"))
        self.pushButton_tihuan.setText(_translate("MainWindow_preprocessing", "替换当前图像"))
        self.label_xuanze.setText(_translate("MainWindow_preprocessing", "选择三个波段生成伪彩色图像"))
        self.pushButton_shengcheng.setText(_translate("MainWindow_preprocessing", "生成图像"))

def main():
    app = QApplication(sys.argv)
    window = MyMainWindow()  # 创建主窗口
    window.show()  # 显示窗口
    sys.exit(app.exec_())  # 进入主事件循环
if __name__ == "__main__":
    main()