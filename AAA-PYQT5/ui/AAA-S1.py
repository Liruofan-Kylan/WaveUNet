# -*- coding: utf-8 -*-

from PyQt5 import QtCore, QtGui, QtWidgets
import sys
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas

class MainWindow(QtWidgets.QMainWindow):
    # 初始化
    def __init__(self):
        super().__init__()
        self.ui = Ui_MainWindow()
        self.ui.setupUi(self)
        self.raw_file = None  # 用于保存选中的 raw 文件路径
        self.hdr_file = None  # 用于保存选中的 hdr 文件路径
        self.raw_data = None  # 保存加载的 raw 数据
        self.hdr_data = None  # 保存加载的 hdr 数据
        self.current_pixmap = None  # 用于保存当前显示的图像

    # 选择jpg格式文件
    def pic_show_jpg(self):
        # 打开文件对话框选择 JPG 图片
        file_dialog = QtWidgets.QFileDialog()
        file_dialog.setNameFilter("Images (*.jpg *.jpeg )")  # 设置文件过滤器
        file_dialog.setViewMode(QtWidgets.QFileDialog.List)  # 设置列表视图
        if file_dialog.exec_():  # 如果用户选择了文件
            file_path = file_dialog.selectedFiles()[0]  # 获取文件路径
            self.display_image_from_file(file_path)  # 显示图片

    # 选择png格式文件
    def pic_show_png(self):
        # 打开文件对话框选择 PNG 图片
        file_dialog = QtWidgets.QFileDialog()
        file_dialog.setNameFilter("Images (*.png )")  # 设置文件过滤器
        file_dialog.setViewMode(QtWidgets.QFileDialog.List)  # 设置列表视图
        if file_dialog.exec_():  # 如果用户选择了文件
            file_path = file_dialog.selectedFiles()[0]  # 获取文件路径
            self.display_image_from_file(file_path)  # 显示图片

    # 展示jpg和png格式的文件
    def display_image_from_file(self, file_path):
        # 使用 QImage 来加载图像
        image = QtGui.QImage(file_path)
        if image.isNull():
            QtWidgets.QMessageBox.warning(self, "错误", "无法加载图像")
            return

        # 获取图像的宽度和高度
        width = image.width()
        height = image.height()

        # 创建 QPixmap 对象，用来显示图像
        pixmap = QtGui.QPixmap.fromImage(image)
        self.current_pixmap = pixmap  # 保存当前图像

        # 获取 graphicsView 的大小
        graphics_view_size = self.ui.graphicsView.size()
        view_width = graphics_view_size.width()
        view_height = graphics_view_size.height()

        # 缩放图像到 graphicsView 的大小
        scaled_pixmap = pixmap.scaled(view_width, view_height,
                                      QtCore.Qt.KeepAspectRatioByExpanding,
                                      QtCore.Qt.SmoothTransformation)

        # 设置 QGraphicsScene
        scene = QtWidgets.QGraphicsScene()
        scene.setSceneRect(0, 0, view_width, view_height)

        # 创建 QGraphicsPixmapItem，用于显示图像
        pixmap_item = QtWidgets.QGraphicsPixmapItem(scaled_pixmap)

        # 将图像项添加到场景
        scene.addItem(pixmap_item)

        # 将场景设置到 graphicsView 中
        self.ui.graphicsView.setScene(scene)

    # 选择raw格式的文件
    def pic_show_raw(self):
        # 点击 RAW 按钮时弹出新的窗口，供用户选择 .raw 和 .hdr 文件
        self.raw_hdr_dialog = RawHdrDialog(self)
        self.raw_hdr_dialog.show()

    def display_image(self, image_data, width, height):
        # 创建 QImage 对象，并读取图片数据
        image = QtGui.QImage(image_data, width, height, QtGui.QImage.Format_RGB888)
        if image.isNull():
            QtWidgets.QMessageBox.warning(self, "错误", "无法加载图像")
            return

        # 创建 QPixmap 对象，用来显示图像
        pixmap = QtGui.QPixmap.fromImage(image)
        self.current_pixmap = pixmap  # 保存当前图像

        # 获取 graphicsView 的大小
        graphics_view_size = self.ui.graphicsView.size()
        view_width = graphics_view_size.width()
        view_height = graphics_view_size.height()

        # 缩放图像到 graphicsView 的大小
        scaled_pixmap = pixmap.scaled(view_width, view_height,
                                      QtCore.Qt.KeepAspectRatioByExpanding,
                                      QtCore.Qt.SmoothTransformation)

        # 设置 QGraphicsScene
        scene = QtWidgets.QGraphicsScene()
        scene.setSceneRect(0, 0, view_width, view_height)

        # 创建 QGraphicsPixmapItem，用于显示图像
        pixmap_item = QtWidgets.QGraphicsPixmapItem(scaled_pixmap)

        # 将图像项添加到场景
        scene.addItem(pixmap_item)

        # 将场景设置到 graphicsView 中
        self.ui.graphicsView.setScene(scene)

    def load_and_display_spectral_image(self, raw_file, hdr_file):
        # 读取高光谱数据并显示图像的函数
        if not os.path.exists(raw_file) or not os.path.exists(hdr_file):
            QtWidgets.QMessageBox.warning(self, "错误", "无法找到所需的文件")
            return

        # 加载数据（这里你可以根据实际需求来读取文件并解析它们）
        raw_data = self.read_raw_file(raw_file, hdr_file)
        if raw_data is None:
            QtWidgets.QMessageBox.warning(self, "错误", "无法读取 RAW 文件")
            return

        # 读取并解析 HDR 文件
        hdr_data = self.read_hdr_file(hdr_file)
        if hdr_data is None:
            QtWidgets.QMessageBox.warning(self, "错误", "无法读取 HDR 文件")
            return

        # 从 raw_data 生成 RGB 图像
        image_data = self.convert_raw_to_rgb(raw_data, hdr_data['width'], hdr_data['height'])

        # 显示图像
        self.display_image(image_data, hdr_data['width'], hdr_data['height'])

        # 保存数据
        self.raw_data = raw_data
        self.hdr_data = hdr_data

    def read_raw_file(self, raw_file, hdr_file):
        # 读取 raw 文件并将其转换为高光谱数据
        try:
            with open(raw_file, 'rb') as f:
                raw_data = f.read()
                # 获取 HDR 文件中的宽度、高度和波段数
                hdr_data = self.read_hdr_file(hdr_file)
                if hdr_data is None:
                    return None

                width = hdr_data['width']
                height = hdr_data['height']
                bands = hdr_data['bands']
                data = np.frombuffer(raw_data, dtype=np.float32)
                data = data.reshape((height, width, bands))
                return data
        except Exception as e:
            print(f"读取 RAW 文件失败: {e}")
            return None

    def read_hdr_file(self, hdr_file):
        # 读取 HDR 文件并解析出图像的宽度、高度、波段数等信息
        try:
            hdr_data = {}
            with open(hdr_file, 'r') as f:
                for line in f:
                    if line.startswith("samples"):
                        hdr_data['width'] = int(line.split('=')[1].strip())
                    elif line.startswith("lines"):
                        hdr_data['height'] = int(line.split('=')[1].strip())
                    elif line.startswith("bands"):
                        hdr_data['bands'] = int(line.split('=')[1].strip())
            return hdr_data
        except Exception as e:
            print(f"读取 HDR 文件失败: {e}")
            return None

    def convert_raw_to_rgb(self, raw_data, width, height):
        # 选择特定的波段10,20,30作为红色、绿色和蓝色通道。
        rgb_data = np.zeros((height, width, 3), dtype=np.uint8)

        # 选择波段：假设波段 10 对应蓝色，20 对应绿色，30 对应红色
        red_band = raw_data[:, :, 30]
        green_band = raw_data[:, :, 20]
        blue_band = raw_data[:, :, 10]

        # 将数据归一化到 [0, 255] 范围
        rgb_data[:, :, 0] = np.clip((red_band - red_band.min()) / (red_band.max() - red_band.min()) * 255, 0,
                                    255).astype(np.uint8)
        rgb_data[:, :, 1] = np.clip((green_band - green_band.min()) / (green_band.max() - green_band.min()) * 255, 0,
                                    255).astype(np.uint8)
        rgb_data[:, :, 2] = np.clip((blue_band - blue_band.min()) / (blue_band.max() - blue_band.min()) * 255, 0,
                                    255).astype(np.uint8)

        return rgb_data

    # 保存上传图像
    def save_image(self):
        if self.current_pixmap:
            # 打开文件对话框让用户选择文件夹
            folder_dialog = QtWidgets.QFileDialog()
            folder_dialog.setFileMode(QtWidgets.QFileDialog.Directory)  # 设置为文件夹选择模式
            folder_dialog.setOption(QtWidgets.QFileDialog.ShowDirsOnly, True)  # 只显示文件夹
            folder_dialog.setDirectory(QtCore.QDir.rootPath())  # 默认路径为根目录

            if folder_dialog.exec_():
                # 获取选择的文件夹路径
                save_dir = folder_dialog.selectedFiles()[0]

                # 设置默认文件名
                save_path = os.path.join(save_dir, "saved_image.png")

                # 保存当前的图像
                if self.current_pixmap.save(save_path):
                    QtWidgets.QMessageBox.information(self, "保存成功", f"图像已成功保存到: {save_path}")
                else:
                    QtWidgets.QMessageBox.warning(self, "保存失败", "图像保存失败！")
        else:
            QtWidgets.QMessageBox.warning(self, "错误", "当前没有图像可以保存")

    # 光谱曲线
    def plot_spectrum(self):
        try:
            # 获取用户输入的坐标
            x = int(self.ui.x_input.text())
            y = int(self.ui.y_input.text())

            # 检查坐标是否有效
            if x < 0 or y < 0 or x >= self.hdr_data['width'] or y >= self.hdr_data['height']:
                QtWidgets.QMessageBox.warning(self, "错误", "坐标超出图像范围")
                return

            # 从 raw_data 中提取该坐标点的光谱数据
            spectrum = self.raw_data[y, x, :]

            # 创建一个新的 matplotlib 图像
            fig, ax = plt.subplots()

            # 绘制光谱曲线
            ax.plot(spectrum)
            ax.set_title(f"Spectrum at: ({x}, {y})")
            ax.set_xlabel("Band Index")
            ax.set_ylabel("Intensity")

            # 将 matplotlib 图形嵌入到 PyQt 图形视图中
            canvas = FigureCanvas(fig)
            canvas.draw()

            # 创建 QGraphicsScene
            scene = QtWidgets.QGraphicsScene(self)
            scene.addWidget(canvas)

            # 将图形显示在 graphicsView_2 中
            self.ui.graphicsView_2.setScene(scene)
        except ValueError:
            QtWidgets.QMessageBox.warning(self, "错误", "请输入有效的坐标")

    # 单波段图像
    def show_single_band_image(self):
        try:
            # 获取用户输入的波段数
            band_number = int(self.ui.band_input.text())  # 获取波段数
            if band_number < 0 or band_number >= self.raw_data.shape[2]:
                QtWidgets.QMessageBox.warning(self, "错误", "波段数超出范围")
                return

            # 从 raw_data 中提取单个波段
            band_data = self.raw_data[:, :, band_number]

            # 将单波段数据转换为图像
            image_data = np.zeros((self.raw_data.shape[0], self.raw_data.shape[1], 3), dtype=np.uint8)
            image_data[:, :, 0] = np.clip((band_data - band_data.min()) / (band_data.max() - band_data.min()) * 255, 0,
                                          255).astype(np.uint8)
            image_data[:, :, 1] = image_data[:, :, 0]
            image_data[:, :, 2] = image_data[:, :, 0]

            # 显示图像
            self.display_image(image_data, self.raw_data.shape[1], self.raw_data.shape[0])
        except ValueError:
            QtWidgets.QMessageBox.warning(self, "错误", "请输入有效的波段数")

    # 单波段光谱曲线
    def show_single_band_spectrum(self):
        # 获取用户输入的坐标和区域大小
        start_x = int(self.ui.start_x_input.text())
        start_y = int(self.ui.start_y_input.text())
        region_length = int(self.ui.region_length_input.text())
        region_width = int(self.ui.region_width_input.text())

        selected_region = self.raw_data[start_x:start_x + region_length, start_y:start_y + region_width, :]
        mean_spectrum = selected_region.mean(axis=(0, 1))  # 求每个波段的平均值

        # 绘制该区域的平均光谱
        self.plot_spectrum(mean_spectrum)

    def plot_spectrum(self, spectrum_data):
        # 在 graphicsView_2 中绘制光谱
        start_x = int(self.ui.start_x_input.text())
        start_y = int(self.ui.start_y_input.text())
        region_length = int(self.ui.region_length_input.text())
        region_width = int(self.ui.region_width_input.text())
        # 使用 matplotlib 绘制光谱图
        fig, ax = plt.subplots()
        ax.plot(spectrum_data)
        ax.set_xlabel('Wavelength Bands')  # 如果不用英文运行时会陷入循环报错，后续会考虑找到解决问题
        ax.set_ylabel('Spectral Value')  # 改为英文
        ax.set_title(f"Average Spectrum at ({start_x},{start_y}) size {region_length}*{region_width}")  # 改为英文

        # 将绘图嵌入到 PyQt 的 graphicsView_2 中
        canvas = FigureCanvas(fig)
        layout = QtWidgets.QVBoxLayout(self.ui.graphicsView_2)
        layout.addWidget(canvas)
        canvas.draw()

    # 保存光谱图像
    def save_spectrum_image(self):
        if self.ui.graphicsView.scene():
            # 获取 QGraphicsView 中的图像项（图像）
            pixmap_item = self.ui.graphicsView.scene().items()[0]  # 获取第一个项
            pixmap = pixmap_item.pixmap()  # 获取图像的 QPixmap

            # 打开文件对话框让用户选择保存路径
            file_dialog = QtWidgets.QFileDialog()
            file_dialog.setDefaultSuffix("png")
            save_path, _ = file_dialog.getSaveFileName(self, "保存光谱图像", "",
                                                       "PNG Image (*.png);;JPEG Image (*.jpg)")

            if save_path:
                # 保存图像
                if pixmap.save(save_path):
                    QtWidgets.QMessageBox.information(self, "保存成功", f"光谱图像已成功保存到: {save_path}")
                else:
                    QtWidgets.QMessageBox.warning(self, "保存失败", "光谱图像保存失败！")
        else:
            QtWidgets.QMessageBox.warning(self, "错误", "当前没有图像可以保存")

    # 保存光谱曲线
    def save_spectrum_curve(self):
        if self.ui.graphicsView_2.scene():
            # 获取 QGraphicsView_2 中的图表（matplotlib 图形）
            widget = self.ui.graphicsView_2.scene().items()[0]  # 获取第一个项
            canvas = widget  # 这里的 widget 应该是 matplotlib 的 canvas

            # 打开文件对话框让用户选择保存路径
            file_dialog = QtWidgets.QFileDialog()
            file_dialog.setDefaultSuffix("png")
            save_path, _ = file_dialog.getSaveFileName(self, "保存光谱曲线", "",
                                                       "PNG Image (*.png);;JPEG Image (*.jpg)")

            if save_path:
                # 保存光谱曲线
                canvas.print_figure(save_path)
                QtWidgets.QMessageBox.information(self, "保存成功", f"光谱曲线已成功保存到: {save_path}")
            else:
                QtWidgets.QMessageBox.warning(self, "保存失败", "光谱曲线保存失败！")
        else:
            QtWidgets.QMessageBox.warning(self, "错误", "当前没有光谱曲线可以保存")

# 用来输入hdr和raw的弹窗
class RawHdrDialog(QtWidgets.QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("raw格式")
        self.setGeometry(500, 300, 650, 200)

        # 创建两个 QLineEdit，用于显示文件路径
        self.raw_line_edit = QtWidgets.QLineEdit(self)
        self.raw_line_edit.setGeometry(50, 30, 400, 30)
        self.raw_line_edit.setPlaceholderText("选择 RAW 文件")  # 设置占位文本

        self.hdr_line_edit = QtWidgets.QLineEdit(self)
        self.hdr_line_edit.setGeometry(50, 80, 400, 30)
        self.hdr_line_edit.setPlaceholderText("选择 HDR 文件")  # 设置占位文本

        # 创建按钮
        self.raw_button = QtWidgets.QPushButton("选择 RAW 文件", self)
        self.raw_button.setGeometry(450, 30, 150, 30)
        self.raw_button.clicked.connect(self.select_raw_file)

        self.hdr_button = QtWidgets.QPushButton("选择 HDR 文件", self)
        self.hdr_button.setGeometry(450, 80, 150, 30)
        self.hdr_button.clicked.connect(self.select_hdr_file)

        self.upload_button = QtWidgets.QPushButton("上传", self)
        self.upload_button.setGeometry(150, 130, 200, 30)
        self.upload_button.clicked.connect(self.upload_files)

        self.raw_file = None
        self.hdr_file = None

    def select_raw_file(self):
        # 选择 raw 文件
        file_dialog = QtWidgets.QFileDialog()
        file_dialog.setNameFilter("RAW Files (*.raw)")
        file_dialog.setViewMode(QtWidgets.QFileDialog.List)
        if file_dialog.exec_():
            self.raw_file = file_dialog.selectedFiles()[0]
            self.raw_line_edit.setText(self.raw_file)  # 在文本框中显示选择的文件路径
            print(f"选择的 RAW 文件: {self.raw_file}")

    def select_hdr_file(self):
        # 选择 hdr 文件
        file_dialog = QtWidgets.QFileDialog()
        file_dialog.setNameFilter("HDR Files (*.hdr)")
        file_dialog.setViewMode(QtWidgets.QFileDialog.List)
        if file_dialog.exec_():
            self.hdr_file = file_dialog.selectedFiles()[0]
            self.hdr_line_edit.setText(self.hdr_file)  # 在文本框中显示选择的文件路径
            print(f"选择的 HDR 文件: {self.hdr_file}")

    def upload_files(self):
        if self.raw_file and self.hdr_file:
            # 调用父窗口的方法加载并显示图像
            self.parent().load_and_display_spectral_image(self.raw_file, self.hdr_file)
            self.close()  # 关闭对话框
        else:
            QtWidgets.QMessageBox.warning(self, "错误", "请先选择 RAW 和 HDR 文件")

class Ui_MainWindow(object):
    def setupUi(self, MainWindow):
        MainWindow.setObjectName("MainWindow")
        MainWindow.resize(1608, 736)

        self.centralwidget = QtWidgets.QWidget(MainWindow)
        self.centralwidget.setObjectName("centralwidget")
        # 选项卡
        self.tabWidget = QtWidgets.QTabWidget(self.centralwidget)
        self.tabWidget.setGeometry(QtCore.QRect(40, 50, 221, 631))
        self.tabWidget.setObjectName("tabWidget")

        self.tab = QtWidgets.QWidget()
        self.tab.setObjectName("tab")

        # 创建原有的三个工具按钮
        self.toolButton_4 = QtWidgets.QToolButton(self.tab)
        self.toolButton_4.setGeometry(QtCore.QRect(60, 40, 101, 22))
        self.toolButton_4.setObjectName("toolButton_4")

        self.toolButton_5 = QtWidgets.QToolButton(self.tab)
        self.toolButton_5.setGeometry(QtCore.QRect(60, 80, 101, 22))
        self.toolButton_5.setObjectName("toolButton_5")

        self.toolButton_6 = QtWidgets.QToolButton(self.tab)
        self.toolButton_6.setGeometry(QtCore.QRect(60, 120, 101, 22))
        self.toolButton_6.setObjectName("toolButton_6")

        # 创建保存图像的工具按钮
        self.save_button = QtWidgets.QToolButton(self.tab)
        self.save_button.setGeometry(QtCore.QRect(60, 160, 101, 22))
        self.save_button.setText("保存图像")
        self.save_button.setObjectName("save_button")
        # 将按钮添加到 tab 页面
        self.tabWidget.addTab(self.tab, "")

        self.tab_2 = QtWidgets.QWidget()
        self.tab_2.setObjectName("tab_2")
        # x and y input boxes
        self.x_input_label = QtWidgets.QLabel(self.tab_2)
        self.x_input_label.setText("X 坐标:")
        self.x_input_label.setGeometry(QtCore.QRect(20, 20, 60, 30))
        # 输入x坐标
        self.x_input = QtWidgets.QLineEdit(self.tab_2)
        self.x_input.setGeometry(QtCore.QRect(80, 20, 100, 30))

        self.y_input_label = QtWidgets.QLabel(self.tab_2)
        self.y_input_label.setText("Y 坐标:")
        self.y_input_label.setGeometry(QtCore.QRect(20, 60, 60, 30))
        # 输入y坐标
        self.y_input = QtWidgets.QLineEdit(self.tab_2)
        self.y_input.setGeometry(QtCore.QRect(80, 60, 100, 30))

        self.toolButton = QtWidgets.QToolButton(self.tab_2)
        self.toolButton.setGeometry(QtCore.QRect(20, 110, 171, 22))
        self.toolButton.setObjectName("toolButton")
        self.tabWidget.addTab(self.tab_2, "")

        # 新增部分：波段数输入框
        self.band_input_label = QtWidgets.QLabel(self.tab_2)
        self.band_input_label.setText("请输入波段数:")
        self.band_input_label.setGeometry(QtCore.QRect(20, 160, 120, 30))
        self.band_input = QtWidgets.QLineEdit(self.tab_2)
        self.band_input.setGeometry(QtCore.QRect(140, 160, 50, 30))

        # 新增按钮：单波段图像查看
        self.single_band_image_button = QtWidgets.QPushButton(self.tab_2)
        self.single_band_image_button.setText("单波段图像查看")
        self.single_band_image_button.setGeometry(QtCore.QRect(20, 200, 150, 30))
        self.single_band_image_button.clicked.connect(MainWindow.show_single_band_image)  # type: ignore

        # 新增输入框：起始x坐标
        self.start_x_input_label = QtWidgets.QLabel(self.tab_2)
        self.start_x_input_label.setText("起始X坐标:")
        self.start_x_input_label.setGeometry(QtCore.QRect(20, 250, 100, 30))
        self.start_x_input = QtWidgets.QLineEdit(self.tab_2)
        self.start_x_input.setGeometry(QtCore.QRect(120, 250, 60, 30))

        # 新增输入框：起始y坐标
        self.start_y_input_label = QtWidgets.QLabel(self.tab_2)
        self.start_y_input_label.setText("起始Y坐标:")
        self.start_y_input_label.setGeometry(QtCore.QRect(20, 290, 100, 30))
        self.start_y_input = QtWidgets.QLineEdit(self.tab_2)
        self.start_y_input.setGeometry(QtCore.QRect(120, 290, 60, 30))

        # 新增输入框：区域长
        self.region_length_label = QtWidgets.QLabel(self.tab_2)
        self.region_length_label.setText("区域长:")
        self.region_length_label.setGeometry(QtCore.QRect(20, 330, 80, 30))
        self.region_length_input = QtWidgets.QLineEdit(self.tab_2)
        self.region_length_input.setGeometry(QtCore.QRect(100, 330, 80, 30))

        # 新增输入框：区域宽
        self.region_width_label = QtWidgets.QLabel(self.tab_2)
        self.region_width_label.setText("区域宽:")
        self.region_width_label.setGeometry(QtCore.QRect(20, 370, 80, 30))
        self.region_width_input = QtWidgets.QLineEdit(self.tab_2)
        self.region_width_input.setGeometry(QtCore.QRect(100, 370, 80, 30))

        # 新增按钮：单波段光谱查看
        self.single_band_spectrum_button = QtWidgets.QPushButton(self.tab_2)
        self.single_band_spectrum_button.setText("单波段光谱查看")
        self.single_band_spectrum_button.setGeometry(QtCore.QRect(20, 410, 150, 30))
        self.single_band_spectrum_button.clicked.connect(MainWindow.show_single_band_spectrum)  # type: ignore

        # 新增按钮：保存光谱图像
        self.save_spectrum_button = QtWidgets.QPushButton(self.tab_2)
        self.save_spectrum_button.setText("保存光谱图像")
        self.save_spectrum_button.setGeometry(QtCore.QRect(20, 450, 150, 30))
        self.save_spectrum_button.clicked.connect(MainWindow.save_spectrum_image)  # type: ignore

        # 新增按钮：其他功能按钮（可以根据需要修改）
        self.other_button = QtWidgets.QPushButton(self.tab_2)
        self.other_button.setText("保存光谱曲线")
        self.other_button.setGeometry(QtCore.QRect(20, 490, 150, 30))
        self.other_button.clicked.connect(MainWindow.save_spectrum_curve)  # type: ignore

        self.graphicsView = QtWidgets.QGraphicsView(self.centralwidget)
        self.graphicsView.setGeometry(QtCore.QRect(310, 70, 511, 511))
        self.graphicsView.setObjectName("graphicsView")

        self.graphicsView_2 = QtWidgets.QGraphicsView(self.centralwidget)
        self.graphicsView_2.setGeometry(QtCore.QRect(850, 70, 711, 511))
        self.graphicsView_2.setObjectName("graphicsView_2")

        MainWindow.setCentralWidget(self.centralwidget)
        self.menubar = QtWidgets.QMenuBar(MainWindow)
        self.menubar.setGeometry(QtCore.QRect(0, 0, 1408, 22))
        self.menubar.setObjectName("menubar")

        self.menu = QtWidgets.QMenu(self.menubar)
        self.menu.setObjectName("menu")
        MainWindow.setMenuBar(self.menubar)

        self.statusbar = QtWidgets.QStatusBar(MainWindow)
        self.statusbar.setObjectName("statusbar")
        MainWindow.setStatusBar(self.statusbar)

        self.actionuser = QtWidgets.QAction(MainWindow)
        self.actionuser.setObjectName("actionuser")
        self.actionout = QtWidgets.QAction(MainWindow)
        self.actionout.setObjectName("actionout")

        self.menu.addAction(self.actionuser)
        self.menu.addAction(self.actionout)
        self.menubar.addAction(self.menu.menuAction())

        self.retranslateUi(MainWindow)

        # 设置按钮的点击事件
        self.tabWidget.setCurrentIndex(0)
        self.toolButton_4.clicked.connect(MainWindow.pic_show_jpg)  # type: ignore
        self.toolButton_5.clicked.connect(MainWindow.pic_show_png)  # type: ignore
        self.toolButton_6.clicked.connect(MainWindow.pic_show_raw)  # type: ignore
        self.save_button.clicked.connect(MainWindow.save_image)  # type: ignore
        self.toolButton.clicked.connect(MainWindow.plot_spectrum)  # type: ignore
        self.save_spectrum_button.clicked.connect(MainWindow.save_spectrum_image)  # 保存光谱图像
        self.other_button.clicked.connect(MainWindow.save_spectrum_curve)  # 保存光谱曲线

        QtCore.QMetaObject.connectSlotsByName(MainWindow)

    def retranslateUi(self, MainWindow):
        _translate = QtCore.QCoreApplication.translate
        MainWindow.setWindowTitle(_translate("MainWindow", "MainWindow"))
        self.toolButton_4.setText(_translate("MainWindow", "JPG"))
        self.toolButton_5.setText(_translate("MainWindow", "PNG"))
        self.toolButton_6.setText(_translate("MainWindow", "RAW"))
        self.save_button.setText(_translate("MainWindow", "保存图像"))
        self.tabWidget.setTabText(self.tabWidget.indexOf(self.tab), _translate("MainWindow", "图像读取"))
        self.toolButton.setText(_translate("MainWindow", "像素点光谱查看"))
        self.tabWidget.setTabText(self.tabWidget.indexOf(self.tab_2), _translate("MainWindow", "光谱查看"))
        self.menu.setTitle(_translate("MainWindow", "用户"))
        self.actionuser.setText(_translate("MainWindow", "user"))
        self.actionout.setText(_translate("MainWindow", "out"))


# 主函数：启动 PyQt5 应用并显示窗口
if __name__ == '__main__':
    app = QtWidgets.QApplication(sys.argv)  # 创建应用对象
    window = MainWindow()  # 创建主窗口对象
    window.show()  # 显示主窗口
    sys.exit(app.exec_())  # 启动事件循环
