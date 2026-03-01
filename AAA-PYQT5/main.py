import numpy as np
import matplotlib.pyplot as plt
import sys
from PyQt5.QtWidgets import QApplication, QFileDialog, QGraphicsPixmapItem
from PyQt5.QtWidgets import QDialog, QGraphicsView, QGraphicsScene, QVBoxLayout, QGraphicsRectItem, QMessageBox
from PyQt5 import QtCore, QtGui, QtWidgets
from PyQt5.QtGui import QImage, QPixmap, QPainter, QPen, QDesktopServices
from PyQt5.QtCore import QRectF, Qt, QUrl, pyqtSignal
import os
from PIL import Image
import time
import pymysql

# 连接file_open_HSI.py
from file_open_HSI import MyMainWindow as HSIWindow
# 连接预处理弹窗
from preprocessing import MyMainWindow as PreprocessingWindow
# 连接分割窗口
from fenge import MyMainWindow as FengeWindow
# 连接智能问答窗口
from ask import MyMainWindow as Ask
# 连接五个参数可视化窗口
from canshu import MyMainWindow as Canshu
# 连接集体保存窗口
from baocun import  MyMainWindow as Baocun
# 连接图像文件格式转换窗口
from zhuanhuan import MyMainWindow as Zhuanhuan
# 连接用户文档窗口
from wendang import MyMainWindow as Wendang

#用来加功能函数的
class MyMainWindow(QtWidgets.QMainWindow):

    # 创建信号用于传递图像数据
    send_image_signal = pyqtSignal(str, QImage)  # 参数1：图像的名称，参数2：QImage对象

    def __init__(self, username=None, user_info=None):
        super().__init__()
        self.ui = Ui_MainWindow()
        self.ui.setupUi(self)

        # 连接“神秘按钮”的点击事件
        self.ui.action_help_kissmyass.triggered.connect(self.open_mystery_button_url)

        # 新增属性来存储是否在单点光谱模式
        self.is_spectrum_mode = False
        # 连接按钮事件来切换模式
        self.ui.pushButton_dandian.clicked.connect(self.toggle_spectrum_mode)

        # 连接动作-HSI
        self.ui.action_file_open_HSI.triggered.connect(self.open_HSI_window)
        # 连接动作-RGB
        self.ui.action_file_open_RGB.triggered.connect(self.open_rgb_image)
        # 初始化缩放因子
        self.zoom_factor = 1.0  # graphicsView_master的缩放因子
        self.zoom_factor_zft = 1.0  # graphicsView_zft的缩放因子
        # 记录当前选择的控件
        self.current_zoom_target = None

        # 新增属性存储hdr_data和raw_data
        self.hdr_data = None
        self.raw_data = None

        # 连接直方图的选择事件
        self.ui.horizontalSlider_zft.valueChanged.connect(self.update_histogram)
        # 连接单波段灰度图像的选择事件-单波段灰度图像
        self.ui.comboBox_image_grey_band.currentIndexChanged.connect(self.display_selected_band_image)
        # 给 graphicsView_image_grey 添加双击事件
        self.ui.graphicsView_image_grey.setContextMenuPolicy(QtCore.Qt.CustomContextMenu)
        self.ui.graphicsView_image_grey.customContextMenuRequested.connect(self.on_graphicsView_image_grey_double_click)
        # 添加双击事件处理函数
        self.ui.graphicsView_master.setMouseTracking(True)
        self.ui.graphicsView_master.mousePressEvent = self.on_image_click


        # 新增属性来存储是否在区域模式
        self.is_area_mode = False
        self.rect_item = None  # 用于存储绘制的矩形
        self.origin_point = None  # 鼠标点击起始点

        self.is_drawing = False  # 解决 AttributeError
        self.is_area_mode = False  # 这个标志用于区域模式切换
        self.rect_item = None  # 存储矩形项
        # 连接区域模式按钮
        self.ui.pushButton_quyv.clicked.connect(self.toggle_area_mode)

        # 为graphicsView_master设置鼠标事件
        self.ui.graphicsView_master.setMouseTracking(True)
        self.ui.graphicsView_master.mousePressEvent = self.on_mouse_press
        self.ui.graphicsView_master.mouseMoveEvent = self.on_mouse_move
        self.ui.graphicsView_master.mouseReleaseEvent = self.on_mouse_release

        # 存储预处理窗口实例
        self.preprocessing_window = None
        # 连接“预处理”按钮，点击后打开预处理窗口
        self.ui.action_edite_preprocessing.triggered.connect(self.open_preprocessing_window)

        self.fenge_window = None  # 初始化
        self.ui.fenge_m1.triggered.connect(self.open_fenge_window)

        # 用于存储子窗口对象
        self.ask_window = None
        # 绑定 action_help_QA 点击事件
        self.ui.action_help_QA.triggered.connect(self.open_ask_window)
        # 打开用户文档
        self.ui.action_help_word.triggered.connect(self.open_wendang_window)

        # 绑定按钮事件
        self.ui.action_view_image_bar.triggered.connect(self.toggle_image_bar)
        self.ui.action_view_parameter_field.triggered.connect(self.toggle_parameter_field)

        # 连接菜单栏的 action 信号到对应的槽函数
        self.child_window = None  # 确保 child_window 在构造函数中初始化
        self.ui.action_Mean_Dice.triggered.connect(lambda: self.open_child_window(0))
        self.ui.action_Mean_lou.triggered.connect(lambda: self.open_child_window(1))
        self.ui.action_Precision_Pre.triggered.connect(lambda: self.open_child_window(2))
        self.ui.action_Recall_Rec.triggered.connect(lambda: self.open_child_window(3))
        self.ui.action_Accuracy_Acc.triggered.connect(lambda: self.open_child_window(4))
        self.ui.action_baocun.triggered.connect(lambda: self.open_child_window(5))
        # 只初始化一次子窗口
        # self.child_window = None  # 用于存储子窗口实例

        # 连接保存按钮的点击事件
        self.ui.action_file_save.triggered.connect(self.open_baocun_window)

        # 连接图像格式转换窗口
        self.ui.action_edite_segmentation.triggered.connect(self.open_zhuanhuan_window)

        # 创建 login_history 表（如果不存在）
        self.create_login_history_table()

        # 将用户名和用户信息传入控件
        self.username = username
        self.user_info = user_info

        # 显示用户名和用户信息
        self.ui.lineEdit_yonghu.setText(self.username)
        # self.ui.textEdit_xinxi.setText(str(self.user_info))
        # 展示用户信息为表格
        self.display_user_info()

        # 记录登录历史
        self.update_login_history()

        # 管理按钮点击
        self.ui.pushButton_guanli.clicked.connect(self.manage_user_info)

        # 退出按钮点击
        self.ui.pushButton_tuichu.clicked.connect(self.logout)

    # 以表格展示用户信息
    def display_user_info(self):
        """以表格形式展示用户信息"""
        user_info_html = """
        <table border="1" cellpadding="5" cellspacing="0" style="border-collapse: collapse; width:200%;">
            <tr>
                <td><b>姓名</b></td>
                <td>{}</td>
            </tr>
            <tr>
                <td><b>密码</b></td>
                <td>{}</td>
            </tr>
            <tr>
                <td><b>电话</b></td>
                <td>{}</td>
            </tr>
        </table>
        """.format(self.user_info.get('name', ''), self.user_info.get('mima', ''), self.user_info.get('num', ''))

        self.ui.textEdit_xinxi.setHtml(user_info_html)
    # 创建登录日志
    def create_login_history_table(self):
        """检查并创建 login_history 表"""
        try:
            connection = pymysql.connect(
                host="localhost",
                user="root",
                password="Lrf16643763687",  # 这里填写你的 MySQL 密码
                database="user",
                port=3306,
                charset="utf8mb4"
            )
            cursor = connection.cursor()

            # 检查表是否已存在
            cursor.execute("SHOW TABLES LIKE 'login_history'")
            result = cursor.fetchone()

            if not result:
                # 如果表不存在，则创建它
                create_table_query = """
                CREATE TABLE login_history (
                    id INT AUTO_INCREMENT PRIMARY KEY,
                    name VARCHAR(255) NOT NULL,
                    login_time DATETIME NOT NULL
                );
                """
                cursor.execute(create_table_query)
                print("login_history 表已创建")

            connection.commit()
            connection.close()

        except pymysql.MySQLError as e:
            print(f"数据库错误: {e}")

    # 更新登陆历史
    def update_login_history(self):
        """更新登录历史"""
        login_time = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
        history = f"用户 {self.username} 于 {login_time} 登录\n"
        self.ui.textEdit_rizhi.append(history)

        # 存储登录信息到数据库
        try:
            connection = pymysql.connect(
                host="localhost",
                user="root",
                password="Lrf16643763687",  # 这里填写你的 MySQL 密码
                database="user",
                port=3306,
                charset="utf8mb4"
            )
            cursor = connection.cursor()
            query = "INSERT INTO login_history (name, login_time) VALUES (%s, %s)"
            cursor.execute(query, (self.username, login_time))
            connection.commit()
            connection.close()
        except pymysql.MySQLError as e:
            print(f"数据库错误: {e}")

    # 管理用户信息
    def manage_user_info(self):
        """管理用户信息（修改基本信息）"""
        # 实现信息修改功能，比如通过弹窗让用户修改
        QMessageBox.information(self, "管理", "进入用户信息管理界面")

    # 退出登录
    def logout(self):
        """退出登录"""
        self.close()
        from denglu import MyMainWindow as LoginWindow
        self.login_window = LoginWindow()
        self.login_window.show()
    # 连接上传HSI窗口
    def open_HSI_window(self):
        # 打开 HSI 窗口
        self.hsi_window = HSIWindow()
        self.hsi_window.ui.rgb_image = None  # 清空先前的图像
        self.hsi_window.show()

        # 等待用户生成RGB图像后获取图像数据
        self.hsi_window.ui.pushButton_4.clicked.connect(self.handle_generate_rgb_image)

        # 连接信号，用于接收 HDR 数据并显示到表格中
        self.hsi_window.hdr_data_signal.connect(self.display_hdr_data)

        # 连接 data_signal，用于接收 HDR 和 RAW 数据并显示到控制台
        self.hsi_window.data_signal.connect(self.display_data)
    # 显示接收到的数据
    def display_data(self, hdr_data, raw_data):
        # 保存接收到的hdr_data和raw_data
        self.hdr_data = hdr_data
        self.raw_data = raw_data

        # 打印 HDR 和 RAW 数据
        print("display_data接收到的HDR数据:", hdr_data)
        print("display_data接收到的RAW数据形状:", raw_data.shape)

        # 根据hdr_data中的bands数量更新comboBox_zft的选项
        if hdr_data and 'bands' in hdr_data:
            bands = hdr_data['bands']
            self.update_comboBox_zft(bands)

            # 根据bands数量更新comboBox_image_grey_band的选项
            self.update_comboBox_image_grey_band(bands)
    # 展示hdr表格
    def display_hdr_data(self, hdr_data):
        # 处理接收到的 HDR 数据并显示到 tableWidget_image_hdr 中
        self.tableWidget_image_hdr.setRowCount(len(hdr_data))  # 设置行数

        for i, (key, value) in enumerate(hdr_data.items()):
            self.tableWidget_image_hdr.setItem(i, 0, QtWidgets.QTableWidgetItem(key))  # 设置类型列
            self.tableWidget_image_hdr.setItem(i, 1, QtWidgets.QTableWidgetItem(str(value)))  # 设置数据列

    # 直方图-滑块范围
    def update_comboBox_zft(self, bands):
        """根据波段数量更新comboBox_zft的选项"""
        self.ui.horizontalSlider_zft.setMinimum(1)  # 最小为1
        self.ui.horizontalSlider_zft.setMaximum(bands)  # 最大为bands数量
        self.ui.horizontalSlider_zft.setValue(1)  # 设置默认选中第一个波段
    # 直方图-选择波段开始绘制
    def update_histogram(self):
        """更新并显示选择波段的直方图"""
        # 获取选择的波段
        selected_band = self.ui.horizontalSlider_zft.value()

        # 获取raw_data中的指定波段数据
        if self.raw_data is not None and selected_band <= self.raw_data.shape[2]:
            band_data = self.raw_data[:, :, selected_band - 1]  # 注意索引从0开始，所以减1

            # 生成直方图
            self.plot_histogram(band_data, selected_band)
    # 直方图-生成
    def plot_histogram(self, band_data, selected_band):
        """生成并展示直方图"""
        # 计算直方图
        print("Min value:", band_data.min())
        print("Max value:", band_data.max())

        plt.figure()

        # 归一化到 [0, 255] 范围
        normalized_band_data = (band_data - band_data.min()) / (band_data.max() - band_data.min()) * 255
        plt.hist(normalized_band_data.flatten(), bins=256, range=(0, 255), color='blue', alpha=0.7)

        # 设置图表标题，显示当前波段号
        plt.title(f"Band {selected_band} Histogram")
        plt.xlabel("Pixel Intensity")
        plt.ylabel("Frequency")

        # 保存图像并显示
        histogram_image_path = 'image/histogram_image.png'
        plt.savefig(histogram_image_path, bbox_inches='tight')
        plt.close()

        # 使用QPixmap显示直方图
        pixmap = QtGui.QPixmap(histogram_image_path)
        scene = QGraphicsScene(self)
        scene.addPixmap(pixmap)
        self.ui.graphicsView_zft.setScene(scene)

    # 单波段灰度-选择波段
    def update_comboBox_image_grey_band(self, bands):
        """
        更新comboBox_image_grey_band，根据波段数量生成选项。
        """
        self.ui.comboBox_image_grey_band.clear()
        self.ui.comboBox_image_grey_band.addItems([f"Band {i + 1}" for i in range(bands)])
    # 单波段灰度-图像展示
    def display_selected_band_image(self):
        """
        当用户选择波段时，显示对应的灰度图像。
        """
        # 获取用户选择的波段索引
        selected_band_index = self.ui.comboBox_image_grey_band.currentIndex()

        if self.raw_data is not None:
            # 获取对应波段的数据（假设raw_data是一个多维数组，其中第三维是波段）
            selected_band_data = self.raw_data[:, :, selected_band_index]

            # 归一化数据到 [0, 255] 范围并转换为 uint8 类型
            normalized_band_data = np.uint8(255 * (selected_band_data - selected_band_data.min()) /
                                            (selected_band_data.max() - selected_band_data.min()))

            # 创建QImage对象，转换为灰度图
            gray_image = QImage(normalized_band_data.data, normalized_band_data.shape[1], normalized_band_data.shape[0],
                                normalized_band_data.strides[0], QImage.Format_Grayscale8)

            # 将灰度图像展示在graphicsView_image_grey
            pixmap = QPixmap.fromImage(gray_image)
            scene = QtWidgets.QGraphicsScene()
            scene.addPixmap(pixmap)
            self.ui.graphicsView_image_grey.setScene(scene)
        else:
            print("没有RAW数据可显示波段图像。")
    # 单波段灰度-双击图像大图
    def on_graphicsView_image_grey_double_click(self, event):
        """双击 graphicsView_image_grey 时显示完整图像"""
        if self.raw_data is not None:
            # 获取当前显示的波段图像数据
            selected_band_index = self.ui.comboBox_image_grey_band.currentIndex()
            selected_band_data = self.raw_data[:, :, selected_band_index]

            # 归一化数据到 [0, 255] 范围
            normalized_band_data = np.uint8(255 * (selected_band_data - selected_band_data.min()) /
                                            (selected_band_data.max() - selected_band_data.min()))

            # 创建并显示大图窗口
            self.show_full_image(normalized_band_data)
        else:
            print("没有RAW数据可显示完整图像。")
    # 单波段灰度-双击图像大图
    def show_full_image(self, image_data):
        """显示完整图像的窗口，并将图像保存为 PNG 格式"""

        # 创建临时文件路径用于保存图像
        temp_image_path = os.path.join(os.getcwd(), "temp_image.png")

        # 使用Pillow库将图像数据转换成PNG并保存
        image = Image.fromarray(image_data)  # 将 NumPy 数组转换为 Pillow 图像对象
        image.save(temp_image_path, format="PNG")

        # 创建一个新的对话框来展示完整图像
        dialog = QDialog(self)
        dialog.setWindowTitle("单波段灰度图像")

        # 创建 QGraphicsView 和 QGraphicsScene 来显示图像
        scene = QGraphicsScene(dialog)

        # 使用 QPixmap 从保存的 PNG 文件加载图像
        pixmap = QPixmap(temp_image_path)

        # 缩放图像到固定大小 800x600
        pixmap = pixmap.scaled(800, 600, QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation)

        # 添加 QPixmap 到场景
        scene.addPixmap(pixmap)

        # 创建新的 QGraphicsView 展示图像
        graphics_view = QGraphicsView(scene, dialog)

        # 设置 QGraphicsView 的对齐方式
        graphics_view.setRenderHint(QPainter.Antialiasing)
        graphics_view.setRenderHint(QPainter.SmoothPixmapTransform)

        # 设置 QGraphicsView 尺寸
        graphics_view.setAlignment(QtCore.Qt.AlignCenter)

        # 设置对话框的固定大小（800x600）
        dialog.resize(850, 650)

        # 将 QGraphicsView 添加到对话框布局中
        dialog.setLayout(QVBoxLayout())
        dialog.layout().addWidget(graphics_view)

        # 设置对话框显示
        dialog.exec_()

        # 删除临时文件（可选）
        os.remove(temp_image_path)
    # 把HSI传到主图
    def handle_generate_rgb_image(self):
        # 获取生成的RGB图像
        rgb_image = self.hsi_window.generate_rgb_image()  # 获取生成的rgb_image

        if rgb_image is not None:
            # 输出图像数据的形状信息到控制台，确保数据已收到
            print(f"收到的RGB图像数据：{rgb_image.shape} (Height, Width, Channels)")

            # 将rgb_image显示在main.py中的graphicsView_master控件
            self.display_rgb_image(rgb_image)
        else:
            print("未生成RGB图像或图像为空")
    def display_rgb_image(self, rgb_image):
        # 将numpy数组转为QImage
        height, width, channel = rgb_image.shape
        bytes_per_line = 3 * width
        q_image = QtGui.QImage(rgb_image.data, width, height, bytes_per_line, QtGui.QImage.Format_RGB888)

        # 将QImage转换为QPixmap
        pixmap = QtGui.QPixmap.fromImage(q_image)

        # 创建一个 QGraphicsScene 并将图片放入其中
        scene = QGraphicsScene(self)
        scene.addPixmap(pixmap)

        # 将场景设置到 QGraphicsView 中
        self.ui.graphicsView_master.setScene(scene)

    # 获取hdr表格数据
    def handle_hdr_data(self):
        hdr_data = self.hsi_window.read_hdr_file()
        if hdr_data is not None:
            self.display_hdr_data(hdr_data)
        else:
            print("未获取到hdr_data")
    # 放置hdr表格内容
    def display_hdr_data(self, hdr_data):
        # 清空表格内容
        self.ui.tableWidget_image_hdr.clearContents()
        self.ui.tableWidget_image_hdr.setRowCount(0)

        if hdr_data:
            # 填充表格的列名
            self.ui.tableWidget_image_hdr.setColumnCount(2)
            self.ui.tableWidget_image_hdr.setHorizontalHeaderLabels(["属性", "值"])

            # 根据 hdr_data 字典的内容填充数据到表格
            row_position = self.ui.tableWidget_image_hdr.rowCount()

            for key, value in hdr_data.items():
                self.ui.tableWidget_image_hdr.insertRow(row_position)
                # 将键和值分别放到每一行的两列
                self.ui.tableWidget_image_hdr.setItem(row_position, 0, QtWidgets.QTableWidgetItem(str(key)))
                self.ui.tableWidget_image_hdr.setItem(row_position, 1, QtWidgets.QTableWidgetItem(str(value)))

                row_position += 1  # 增加行数
        else:
            print("HDR数据为空或格式不正确")

    # 单点-坐标获取
    def on_image_click(self, event):
        """单点模式下的鼠标点击事件"""
        if not self.is_spectrum_mode:
            return  # 只有在单点模式下才处理点击事件

        click_pos = self.ui.graphicsView_master.mapToScene(event.pos())
        x_pos = click_pos.x()
        y_pos = click_pos.y()

        # 显示坐标
        self.ui.plainTextEdit_image_pixels_x.setPlainText(f"{x_pos:.2f}")
        self.ui.plainTextEdit_image_pixels_y.setPlainText(f"{y_pos:.2f}")

        # 获取光谱数据
        self.plot_spectrum_at_point(x_pos, y_pos)
    #单点-获取该点光谱数据
    def plot_spectrum_at_point(self, x_pos, y_pos):
        # 需要根据x_pos和y_pos获取该点的光谱数据
        if self.hdr_data is not None and self.raw_data is not None:
            # 获取该点在raw_data中的索引 (假设raw_data是一个二维数组，表示像素数据)
            # 假设raw_data的形状为 (height, width, bands)，其中bands表示光谱波段数
            x_idx = int(round(x_pos))
            y_idx = int(round(y_pos))

            # 确保索引不超出范围
            x_idx = np.clip(x_idx, 0, self.raw_data.shape[1] - 1)  # width范围 [0, 2447]
            y_idx = np.clip(y_idx, 0, self.raw_data.shape[0] - 1)  # height范围 [0, 2047]

            # 获取该点的光谱数据
            spectrum = self.raw_data[y_idx, x_idx, :]

            # 在xiangsudian_image_pixels中绘制光谱曲线
            self.display_spectrum_curve(spectrum)
    # 单点-绘制该点光谱曲线
    def display_spectrum_curve(self, spectrum):
        # 使用Matplotlib绘制光谱曲线
        plt.figure(figsize=(5, 4))
        plt.plot(spectrum)
        plt.title("Spectrum at Clicked Point")
        plt.xlabel("Band")
        plt.ylabel("Intensity")

        # 将绘制好的图像保存到QImage
        plt.savefig('spectrum_dd_plot.png', format='png')
        plt.close()

        # 加载图像并显示在xiangsudian_image_pixels
        image = QtGui.QImage('spectrum_dd_plot.png')
        pixmap = QtGui.QPixmap.fromImage(image)
        scene = QtWidgets.QGraphicsScene()
        scene.addPixmap(pixmap)
        self.ui.xiangsudian_image_pixels.setScene(scene)
    # 单点-切换模式
    def toggle_spectrum_mode(self):
        """切换单点光谱模式"""
        if self.is_area_mode:
            QMessageBox.warning(self, "模式切换失败", "当前处于区域模式，请先退出区域模式后再尝试切换到单点模式！")
            return

        # 切换模式标志
        self.is_spectrum_mode = not self.is_spectrum_mode

        if self.is_spectrum_mode:
            QMessageBox.information(self, "模式切换", "已切换到单点光谱模式")
            print("切换到单点光谱模式")
            self.ui.graphicsView_master.resetTransform()
            self.ui.graphicsView_master.mousePressEvent = self.on_image_click  # 绑定单点点击事件
        else:
            QMessageBox.information(self, "模式切换", "已退出单点光谱模式")
            print("退出单点光谱模式")
            self.ui.graphicsView_master.mousePressEvent = lambda event: None  # 清除鼠标事件

    # 区域-切换模式
    def toggle_area_mode(self):
        """切换区域模式"""
        if self.is_spectrum_mode:
            QMessageBox.warning(self, "模式切换失败", "当前处于单点模式，请先退出单点模式后再尝试切换到区域模式！")
            return

        self.is_area_mode = not self.is_area_mode

        if self.is_area_mode:
            QMessageBox.information(self, "模式切换", "已切换到区域模式")
            print("切换到区域模式")
            self.ui.graphicsView_master.resetTransform()
            self.ui.graphicsView_master.mousePressEvent = self.on_mouse_press  # 绑定区域绘制事件
            self.ui.graphicsView_master.mouseMoveEvent = self.on_mouse_move
            self.ui.graphicsView_master.mouseReleaseEvent = self.on_mouse_release
        else:
            QMessageBox.information(self, "模式切换", "已退出区域模式")
            print("退出区域模式")
            if self.rect_item:
                self.ui.graphicsView_master.scene().removeItem(self.rect_item)
            self.rect_item = None

            # 清除鼠标事件，防止干扰
            self.ui.graphicsView_master.mousePressEvent = lambda event: None
            self.ui.graphicsView_master.mouseMoveEvent = lambda event: None
            self.ui.graphicsView_master.mouseReleaseEvent = lambda event: None
    # 区域-禁用鼠标滚轮
    def set_wheel_event_enabled(self, enabled):
        """启用或禁用鼠标滚轮缩放功能"""
        if enabled:
            self.ui.graphicsView_master.wheelEvent = self.wheelEvent
        else:
            self.ui.graphicsView_master.wheelEvent = lambda event: None  # 禁用滚轮事件
    # 区域-鼠标按下的点开始
    def on_mouse_press(self, event):
        """鼠标按下事件，记录起始点，开始绘制矩形"""
        if self.is_area_mode:
            # 清除之前的矩形框（如果有）
            if self.rect_item:
                self.ui.graphicsView_master.scene().removeItem(self.rect_item)

            # 获取鼠标点击的**场景坐标**
            scene_pos = self.ui.graphicsView_master.mapToScene(event.pos())

            # 记录起始点（使用场景坐标）
            self.origin_point = scene_pos
            self.rect_item = QGraphicsRectItem(QRectF(self.origin_point, self.origin_point))
            self.rect_item.setPen(QPen(Qt.red))  # 设置矩形框颜色为红色
            self.ui.graphicsView_master.scene().addItem(self.rect_item)

            # 设置为正在绘制状态
            self.is_drawing = True
    # 区域-鼠标区域大小
    def on_mouse_move(self, event):
        """鼠标移动事件，用于实时更新矩形大小"""
        if self.is_area_mode and self.is_drawing and self.rect_item:
            # 获取鼠标移动的**场景坐标**
            scene_pos = self.ui.graphicsView_master.mapToScene(event.pos())

            # 只有在正在绘制状态下才更新矩形
            if self.origin_point:
                rect = QRectF(self.origin_point, scene_pos).normalized()
                self.rect_item.setRect(rect)
    # 区域-鼠标释放并固定大小
    def on_mouse_release(self, event):
        """鼠标释放事件，完成矩形选择，并固定大小"""
        if self.is_area_mode and self.rect_item:
            # 计算最终的矩形区域（使用场景坐标）
            rect = self.rect_item.rect()
            x, y, w, h = rect.x(), rect.y(), rect.width(), rect.height()

            # 填充文本框
            self.ui.plainTextEdit_image_average_x.setPlainText(str(int(x)))
            self.ui.plainTextEdit_image_average_y.setPlainText(str(int(y)))
            self.ui.plainTextEdit_image_average_w.setPlainText(str(int(w)))
            self.ui.plainTextEdit_image_average_h.setPlainText(str(int(h)))

            # 计算并绘制区域的平均光谱曲线
            self.calculate_and_display_spectrum(x, y, w, h)

            # 结束绘制状态，矩形不会再被修改
            self.is_drawing = False
    # 区域-计算平均曲线
    def calculate_and_display_spectrum(self, x, y, w, h):
        """根据选定区域计算平均光谱曲线并显示"""
        # 假设 raw_data 是一个多维数组，其中包含每个像素的光谱数据
        if self.raw_data is None:
            return

        # 获取选定区域的raw_data
        selected_area = self.raw_data[int(y):int(y + h), int(x):int(x + w), :]

        # 计算每个波段的平均值
        avg_spectrum = np.mean(selected_area, axis=(0, 1))  # 在x, y轴上求平均

        # 绘制光谱曲线
        self.plot_spectrum(avg_spectrum)
    # 区域-绘制曲线并展示
    def plot_spectrum(self, avg_spectrum):
        """绘制平均光谱曲线"""
        plt.plot(avg_spectrum)
        plt.xlabel('Band')
        plt.ylabel('Intensity')
        plt.title('Average Spectrum')

        # 将光谱曲线显示在graphicsView_image_average中
        plt.tight_layout()
        plt.savefig('spectrum_qy_plot.png')
        plt.close()

        # 加载并显示图像
        image = QImage('spectrum_qy_plot.png')
        pixmap = QPixmap.fromImage(image)
        scene = QGraphicsScene()
        scene.addPixmap(pixmap)
        self.ui.graphicsView_image_average.setScene(scene)

    # 鼠标点击事件
    def mousePressEvent(self, event):
        # 鼠标点击事件，判断点击的是哪个控件并设置为当前缩放目标
        if self.ui.graphicsView_master.geometry().contains(event.pos()):
            self.current_zoom_target = 'master'
            print(f"Current zoom target: master")
        elif self.ui.graphicsView_zft.geometry().contains(event.pos()):
            self.current_zoom_target = 'zft'
            print(f"Current zoom target: zft")
        else:
            self.current_zoom_target = None
            print(f"Current zoom target: None")
    # 鼠标滚轮缩放
    def wheelEvent(self, event):
        if self.is_spectrum_mode or self.is_area_mode:
            # 如果是在单点光谱模式或区域模式，禁用滚轮缩放
            return

        # 直接判断鼠标在哪个视图上滚动，进行缩放
        if self.ui.graphicsView_master.geometry().contains(event.pos()):
            # 在 graphicsView_master 上滚动
            if event.angleDelta().y() > 0:  # 滚轮向上
                self.zoom_factor *= 1.1
            else:  # 滚轮向下
                self.zoom_factor /= 1.1
            self.ui.graphicsView_master.resetTransform()
            self.ui.graphicsView_master.scale(self.zoom_factor, self.zoom_factor)
            print(f"Zooming on master: {self.zoom_factor}")

        elif self.ui.graphicsView_zft.geometry().contains(event.pos()):
            # 在 graphicsView_zft 上滚动
            if event.angleDelta().y() > 0:  # 滚轮向上
                self.zoom_factor_zft *= 1.1
            else:  # 滚轮向下
                self.zoom_factor_zft /= 1.1
            self.ui.graphicsView_zft.resetTransform()
            self.ui.graphicsView_zft.scale(self.zoom_factor_zft, self.zoom_factor_zft)
            print(f"Zooming on zft: {self.zoom_factor_zft}")

    # 打开RGB
    def open_rgb_image(self):
        # 打开文件选择对话框，选择图像文件
        file_dialog = QFileDialog(self)
        file_dialog.setFileMode(QFileDialog.ExistingFiles)
        file_dialog.setNameFilter("Image Files (*.jpg *.png)")
        file_dialog.setViewMode(QFileDialog.List)

        # 如果用户选择了文件
        if file_dialog.exec_():
            file_paths = file_dialog.selectedFiles()
            if file_paths:
                image_path = file_paths[0]  # 获取选择的第一个文件路径

                # 使用 QPixmap 加载图片
                pixmap = QtGui.QPixmap(image_path)

                # 创建一个 QGraphicsScene 并将图片放入其中
                scene = QGraphicsScene(self)
                scene.addPixmap(pixmap)
                self.ui.graphicsView_master.setScene(scene)  # 将场景设置到 QGraphicsView 中

    # 全民提肛迫在眉睫
    def open_mystery_button_url(self):
        url = "https://www.bilibili.com/video/BV16Y4y1c7mR/?spm_id_from=333.337.search-card.all.click&vd_source=23f05ff43e79acad497227b420a778bb"
        QDesktopServices.openUrl(QUrl(url))

    #打开预处理弹窗
    def open_preprocessing_window(self):
        """打开预处理窗口并传递数据"""
        if self.preprocessing_window is None:  # 避免重复打开窗口
            self.preprocessing_window = PreprocessingWindow()

        # 确保 hdr_data 和 raw_data 已经加载
        if self.hdr_data is not None and self.raw_data is not None:
            self.preprocessing_window.set_data(self.hdr_data, self.raw_data)
            # 连接信号，将信号与槽函数连接
            self.preprocessing_window.data_signal.connect(self.receive_data_from_preprocessing)
        else:
            QMessageBox.warning(self, "错误", "请先加载 HSI 数据")

        self.preprocessing_window.show()

    # 接收预处理窗口数据
    def receive_data_from_preprocessing(self, rgb_data, calibrated_data):
        """接收来自预处理窗口的数据"""
        # 输出接收到的数据情况
        self.raw_data = calibrated_data  # 存储数据
        print("接收到的图像数据（RGB）：", rgb_data.shape)
        print("接收到的光谱数据：", calibrated_data.shape)

        # 将RGB图像数据转为QImage
        self.display_rgb_image_in_view(rgb_data)
    def display_rgb_image_in_view(self, rgb_image):
        """将RGB图像显示在主窗口的图像控件中"""
        # 将numpy图像转换为QImage
        height, width, channel = rgb_image.shape
        bytes_per_line = 3 * width
        q_image = QImage(rgb_image.data, width, height, bytes_per_line, QImage.Format_RGB888)

        # 转换为 QPixmap 以便在 QGraphicsView 中显示
        pixmap = QPixmap.fromImage(q_image)

        # 创建 QGraphicsScene
        scene = QGraphicsScene()
        scene.addPixmap(pixmap)

        # 设置场景到 graphicsView_master
        self.ui.graphicsView_master.setScene(scene)

    # 打开图像分割窗口
    def open_fenge_window(self):
        """打开图像分割窗口，并传递 calibrated_data"""
        if self.raw_data is None:
            QMessageBox.warning(self, "警告", "没有可用的光谱数据！")
            return
        if self.fenge_window is None or not self.fenge_window.isVisible():
            self.fenge_window = FengeWindow(self.raw_data)
        self.fenge_window.show()

    # 打开智能问答窗口
    def open_ask_window(self):
        """打开智能问答子窗口"""
        if self.ask_window is None:  # 避免重复打开窗口
            self.ask_window = Ask()
        self.ask_window.show()  # 显示窗口
        self.ask_window.activateWindow()  # 激活窗口

    def toggle_image_bar(self):
        """恢复基本处理栏"""
        if self.ui.image_bar.isHidden():  # 如果被隐藏，则显示
            self.ui.image_bar.show()
        else:
            QMessageBox.information(self, "提示", "基本处理栏已显示，无需重复操作！")

    def toggle_parameter_field(self):
        """恢复参数可视化栏"""
        if self.ui.parameter_field.isHidden():  # 如果被隐藏，则显示
            self.ui.parameter_field.show()
        else:
            QMessageBox.information(self, "提示", "参数可视化栏已显示，无需重复操作！")

    # 打开五个参数可视化窗口
    def open_child_window(self, page_index):
        print(f"准备打开子窗口，选择的页面索引是: {page_index}")

        try:
            if self.child_window is None:
                print("子窗口未初始化，正在初始化子窗口...")
                self.child_window = Canshu()  # 初始化子窗口
            else:
                print("子窗口已经初始化，直接显示子窗口...")

            # 显示子窗口
            self.child_window.show()

            # 确保切换到正确的页面
            print(f"切换到 toolBox_baocun 页面，索引: {page_index}")
            self.child_window.ui.toolBox_baocun.setCurrentIndex(page_index)  # 修改为正确的控件名称

            print(f"子窗口成功打开，并切换到页面 {page_index}。")

        except Exception as e:
            error_message = f"打开子窗口时发生错误: {e}"
            print(error_message)
            QMessageBox.critical(self, "错误", error_message)

    # 打开集体保存窗口
    def open_baocun_window(self):
        self.baocun_window = Baocun()

        # 获取各个图像控件中的图像并发送信号
        images = {
            "graphicsView_master": self.get_image_from_view(self.ui.graphicsView_master),
            "graphicsView_zft": self.get_image_from_view(self.ui.graphicsView_zft),
            "xiangsudian_image_pixels": self.get_image_from_view(self.ui.xiangsudian_image_pixels),
            "graphicsView_image_grey": self.get_image_from_view(self.ui.graphicsView_image_grey),
            "graphicsView_image_average": self.get_image_from_view(self.ui.graphicsView_image_average),
        }

        for name, img in images.items():
            self.send_image_signal.emit(name, img)

        # 显示窗口
        self.baocun_window.show()

    # 获取主窗口控件中的图像
    def get_image_from_view(self, view):
        # 获取 QGraphicsView 中的图像（假设你使用 QPixmap 来显示图像）
        scene = view.scene()
        if scene:
            item = scene.items()[0]  # 获取第一个图像项
            if isinstance(item, QGraphicsPixmapItem):
                return item.pixmap().toImage()  # 返回 QImage 对象
        return QImage()  # 如果没有图像则返回空 QImage

    # 打开图像格式转换窗口
    def open_zhuanhuan_window(self):
        # 打开zhuanhuan.py中的MyMainWindow窗口
        self.zhuanhuan_window = Zhuanhuan()  # 创建子窗口
        self.zhuanhuan_window.show()  # 执行该窗口

    # 打开用户文档窗口
    def open_wendang_window(self):
        self.wendang_window = Wendang()
        self.wendang_window.show()

class Ui_MainWindow(object):
    def setupUi(self, MainWindow):
        # 主窗口
        MainWindow.setObjectName("MainWindow")
        MainWindow.resize(1619, 1204)
        # 主窗口中央控件
        self.centralwidget_master = QtWidgets.QWidget(MainWindow)
        self.centralwidget_master.setObjectName("centralwidget_master")
        # 水平布局管理器，让主图自适应
        self.horizontalLayout = QtWidgets.QHBoxLayout(self.centralwidget_master)
        self.horizontalLayout.setContentsMargins(0, 0, 0, 0)
        self.horizontalLayout.setSpacing(0)
        self.horizontalLayout.setObjectName("horizontalLayout")
        # 主图的frame
        self.frame_master = QtWidgets.QFrame(self.centralwidget_master)
        self.frame_master.setFrameShape(QtWidgets.QFrame.StyledPanel)
        self.frame_master.setFrameShadow(QtWidgets.QFrame.Raised)
        self.frame_master.setObjectName("frame_master")
        # 主图垂直布局管理器
        self.verticalLayout_4 = QtWidgets.QVBoxLayout(self.frame_master)
        self.verticalLayout_4.setContentsMargins(0, 0, 0, 0)
        self.verticalLayout_4.setSpacing(0)
        self.verticalLayout_4.setObjectName("verticalLayout_4")
        # 主图的控件，G什么view
        self.graphicsView_master = QtWidgets.QGraphicsView(self.frame_master)
        self.graphicsView_master.setObjectName("graphicsView_master")
        # 主图垂直布局，水平布局，中央控件
        self.verticalLayout_4.addWidget(self.graphicsView_master)
        self.horizontalLayout.addWidget(self.frame_master)
        MainWindow.setCentralWidget(self.centralwidget_master)
        # 头部栏
        self.menubar = QtWidgets.QMenuBar(MainWindow)
        self.menubar.setGeometry(QtCore.QRect(0, 0, 1019, 22))
        self.menubar.setObjectName("menubar")
        # 头部栏-文件
        self.menu_file = QtWidgets.QMenu(self.menubar)
        self.menu_file.setObjectName("menu_file")
        self.menu_file_open = QtWidgets.QMenu(self.menu_file)
        self.menu_file_open.setObjectName("menu_file_open")
        # 头部栏-
        self.menu_edite = QtWidgets.QMenu(self.menubar)
        self.menu_edite.setObjectName("menu_edite")
        # 头部栏-视图
        self.menu_view = QtWidgets.QMenu(self.menubar)
        self.menu_view.setObjectName("menu_view")
        # 头部栏-帮助
        self.menu_help = QtWidgets.QMenu(self.menubar)
        self.menu_help.setObjectName("menu_help")
        # 头部栏-分析
        self.menu_analysis = QtWidgets.QMenu(self.menubar)
        self.menu_analysis.setObjectName("menu_analysis")
        # 头部栏-分割指标可视化
        self.menu_zhibiao = QtWidgets.QMenu(self.menu_analysis)
        self.menu_zhibiao.setObjectName("menu_zhibiao")
        # 头部栏-图像分割
        self.menu_fenge = QtWidgets.QMenu(self.menu_analysis)
        self.menu_fenge.setObjectName("menu_fenge")
        MainWindow.setMenuBar(self.menubar)
        # 没用到的底部状态栏
        self.statusbar = QtWidgets.QStatusBar(MainWindow)
        self.statusbar.setObjectName("statusbar")
        MainWindow.setStatusBar(self.statusbar)
        # 基本处理栏-侧边栏##########################################################################################
        self.image_bar = QtWidgets.QDockWidget(MainWindow)
        self.image_bar.setMinimumSize(QtCore.QSize(264, 759))
        self.image_bar.setLayoutDirection(QtCore.Qt.LeftToRight)
        self.image_bar.setObjectName("image_bar")
        # 基本处理栏
        self.dockWidgetContents_image = QtWidgets.QWidget()
        self.dockWidgetContents_image.setObjectName("dockWidgetContents_image")
        # 基本处理栏的垂直布局
        self.verticalLayout = QtWidgets.QVBoxLayout(self.dockWidgetContents_image)
        self.verticalLayout.setContentsMargins(0, 0, 0, 0)
        self.verticalLayout.setSpacing(0)
        self.verticalLayout.setObjectName("verticalLayout")
        # 基本处理栏的自适应frame
        self.frame_image = QtWidgets.QFrame(self.dockWidgetContents_image)
        self.frame_image.setFrameShape(QtWidgets.QFrame.StyledPanel)
        self.frame_image.setFrameShadow(QtWidgets.QFrame.Raised)
        self.frame_image.setObjectName("frame_image")
        # 基本处理栏的垂直布局
        self.verticalLayout_3 = QtWidgets.QVBoxLayout(self.frame_image)
        self.verticalLayout_3.setObjectName("verticalLayout_3")
        # 基本处理栏的hdr标题
        self.splitter = QtWidgets.QSplitter(self.frame_image)
        self.splitter.setOrientation(QtCore.Qt.Vertical)
        self.splitter.setObjectName("splitter")
        self.label_image_hdr_data = QtWidgets.QLabel(self.splitter)
        self.label_image_hdr_data.setObjectName("label_image_hdr_data")
        # self.verticalLayout_3.addWidget(self.label_image_hdr_data)分割的时候改的

        # 基本处理栏的滑轮
        self.scrollArea_image_hdr = QtWidgets.QScrollArea(self.splitter)
        self.scrollArea_image_hdr.setVerticalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOn)
        self.scrollArea_image_hdr.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOn)
        self.scrollArea_image_hdr.setWidgetResizable(True)
        self.scrollArea_image_hdr.setObjectName("scrollArea_image_hdr")
        # 基本处理栏的hdr滑轮
        self.scrollAreaWidgetContents_image_hdr = QtWidgets.QWidget()
        self.scrollAreaWidgetContents_image_hdr.setGeometry(QtCore.QRect(0, 0, 381, 125))
        self.scrollAreaWidgetContents_image_hdr.setObjectName("scrollAreaWidgetContents_image_hdr")
        # 垂直布局
        self.verticalLayout_2 = QtWidgets.QVBoxLayout(self.scrollAreaWidgetContents_image_hdr)
        self.verticalLayout_2.setContentsMargins(0, 0, 0, 0)
        self.verticalLayout_2.setSpacing(0)
        self.verticalLayout_2.setObjectName("verticalLayout_2")

        self.frame_image_hdr = QtWidgets.QFrame(self.scrollAreaWidgetContents_image_hdr)
        self.frame_image_hdr.setFrameShape(QtWidgets.QFrame.StyledPanel)
        self.frame_image_hdr.setFrameShadow(QtWidgets.QFrame.Raised)
        self.frame_image_hdr.setObjectName("frame_image_hdr")

        self.gridLayout = QtWidgets.QGridLayout(self.frame_image_hdr)
        self.gridLayout.setContentsMargins(0, 0, 0, 0)
        self.gridLayout.setSpacing(0)
        self.gridLayout.setObjectName("gridLayout")
        # 展示hdr文件的窗口
        self.tableWidget_image_hdr = QtWidgets.QTableWidget(self.frame_image_hdr)
        self.tableWidget_image_hdr.setObjectName("tableWidget_image_hdr")
        self.tableWidget_image_hdr.setColumnCount(2)
        self.tableWidget_image_hdr.setHorizontalHeaderLabels(["类型", "数据"])
        self.tableWidget_image_hdr.setRowCount(0)

        self.gridLayout.addWidget(self.tableWidget_image_hdr, 0, 0, 1, 1)
        self.verticalLayout_2.addWidget(self.frame_image_hdr)
        self.scrollArea_image_hdr.setWidget(self.scrollAreaWidgetContents_image_hdr)

        self.label_zft = QtWidgets.QLabel(self.splitter)
        self.label_zft.setObjectName("label_zft")
        # 侧边栏的直方图
        self.graphicsView_zft = QtWidgets.QGraphicsView(self.splitter)
        self.graphicsView_zft.setMinimumSize(QtCore.QSize(0, 150))
        self.graphicsView_zft.setObjectName("graphicsView_zft")

        # 直方图的波段滑动条
        self.horizontalSlider_zft = QtWidgets.QSlider(self.splitter)
        self.horizontalSlider_zft.setPageStep(1)
        self.horizontalSlider_zft.setOrientation(QtCore.Qt.Horizontal)
        self.horizontalSlider_zft.setObjectName("horizontalSlider_zft")
        self.horizontalSlider_zft.setPageStep(1)# 设置 pageStep 为 1
        # 单波段灰度图签
        self.tabWidget_image_pixels_grey_average = QtWidgets.QTabWidget(self.splitter)
        self.tabWidget_image_pixels_grey_average.setObjectName("tabWidget_image_pixels_grey_average")

        self.tab_image_pixels = QtWidgets.QWidget()
        self.tab_image_pixels.setObjectName("tab_image_pixels")
        self.gridLayout_2 = QtWidgets.QGridLayout(self.tab_image_pixels)
        self.gridLayout_2.setContentsMargins(0, 0, 0, 0)
        self.gridLayout_2.setSpacing(0)
        self.gridLayout_2.setObjectName("gridLayout_2")
        self.frame_image_pixels = QtWidgets.QFrame(self.tab_image_pixels)
        self.frame_image_pixels.setFrameShape(QtWidgets.QFrame.StyledPanel)
        self.frame_image_pixels.setFrameShadow(QtWidgets.QFrame.Raised)
        self.frame_image_pixels.setObjectName("frame_image_pixels")
        self.formLayout = QtWidgets.QFormLayout(self.frame_image_pixels)
        self.formLayout.setObjectName("formLayout")
        # x标签
        self.label_image_pixels_x = QtWidgets.QLabel(self.frame_image_pixels)
        self.label_image_pixels_x.setObjectName("label_image_pixels_x")
        self.formLayout.setWidget(1, QtWidgets.QFormLayout.LabelRole, self.label_image_pixels_x)
        # 像素坐标x框
        self.plainTextEdit_image_pixels_x = QtWidgets.QPlainTextEdit(self.frame_image_pixels)
        self.plainTextEdit_image_pixels_x.setMinimumSize(QtCore.QSize(0, 0))
        self.plainTextEdit_image_pixels_x.setMaximumSize(QtCore.QSize(16777215, 25))
        self.plainTextEdit_image_pixels_x.setObjectName("plainTextEdit_image_pixels_x")
        self.formLayout.setWidget(1, QtWidgets.QFormLayout.FieldRole, self.plainTextEdit_image_pixels_x)
        # y标签
        self.label_image_pixels_y = QtWidgets.QLabel(self.frame_image_pixels)
        self.label_image_pixels_y.setObjectName("label_image_pixels_y")
        self.formLayout.setWidget(2, QtWidgets.QFormLayout.LabelRole, self.label_image_pixels_y)
        # 像素坐标y框
        self.plainTextEdit_image_pixels_y = QtWidgets.QPlainTextEdit(self.frame_image_pixels)
        self.plainTextEdit_image_pixels_y.setMaximumSize(QtCore.QSize(16777215, 25))
        self.plainTextEdit_image_pixels_y.setObjectName("plainTextEdit_image_pixels_y")
        self.formLayout.setWidget(2, QtWidgets.QFormLayout.FieldRole, self.plainTextEdit_image_pixels_y)
        # 像素点曲线图像
        self.xiangsudian_image_pixels = QtWidgets.QGraphicsView(self.frame_image_pixels)
        self.xiangsudian_image_pixels.setMinimumSize(QtCore.QSize(200, 200))
        self.xiangsudian_image_pixels.setObjectName("xiangsudian_image_pixels")
        self.formLayout.setWidget(3, QtWidgets.QFormLayout.SpanningRole, self.xiangsudian_image_pixels)
        # 单点按钮
        self.pushButton_dandian = QtWidgets.QPushButton(self.frame_image_pixels)
        self.pushButton_dandian.setObjectName("pushButton_dandian")
        self.formLayout.setWidget(0, QtWidgets.QFormLayout.SpanningRole, self.pushButton_dandian)

        self.gridLayout_2.addWidget(self.frame_image_pixels, 0, 0, 1, 1)
        self.tabWidget_image_pixels_grey_average.addTab(self.tab_image_pixels, "")
        self.tab_image_grey = QtWidgets.QWidget()
        self.tab_image_grey.setObjectName("tab_image_grey")
        self.gridLayout_3 = QtWidgets.QGridLayout(self.tab_image_grey)
        self.gridLayout_3.setContentsMargins(0, 0, 0, 0)
        self.gridLayout_3.setSpacing(0)
        self.gridLayout_3.setObjectName("gridLayout_3")
        self.frame_image_grey = QtWidgets.QFrame(self.tab_image_grey)
        self.frame_image_grey.setFrameShape(QtWidgets.QFrame.StyledPanel)
        self.frame_image_grey.setFrameShadow(QtWidgets.QFrame.Raised)
        self.frame_image_grey.setObjectName("frame_image_grey")
        self.gridLayout_5 = QtWidgets.QGridLayout(self.frame_image_grey)
        self.gridLayout_5.setContentsMargins(0, 0, 0, 0)
        self.gridLayout_5.setSpacing(0)
        self.gridLayout_5.setObjectName("gridLayout_5")
        # 单波段灰度图选择波段框
        self.comboBox_image_grey_band = QtWidgets.QComboBox(self.frame_image_grey)
        self.comboBox_image_grey_band.setObjectName("comboBox_image_grey_band")
        # 单波段灰度图签
        self.gridLayout_5.addWidget(self.comboBox_image_grey_band, 0, 2, 1, 1)
        self.label_image_grey_band = QtWidgets.QLabel(self.frame_image_grey)
        self.label_image_grey_band.setMaximumSize(QtCore.QSize(35, 16777215))
        self.label_image_grey_band.setObjectName("label_image_grey_band")
        self.gridLayout_5.addWidget(self.label_image_grey_band, 0, 1, 1, 1)
        # 单波段灰度图展示
        self.graphicsView_image_grey = QtWidgets.QGraphicsView(self.frame_image_grey)
        self.graphicsView_image_grey.setMinimumSize(QtCore.QSize(200, 200))
        self.graphicsView_image_grey.setObjectName("graphicsView_image_grey")
        self.gridLayout_5.addWidget(self.graphicsView_image_grey, 1, 1, 1, 2)
        self.gridLayout_3.addWidget(self.frame_image_grey, 0, 0, 1, 1)
        self.tabWidget_image_pixels_grey_average.addTab(self.tab_image_grey, "")

        self.tab_image_average = QtWidgets.QWidget()
        self.tab_image_average.setObjectName("tab_image_average")
        self.gridLayout_4 = QtWidgets.QGridLayout(self.tab_image_average)
        self.gridLayout_4.setContentsMargins(0, 0, 0, 0)
        self.gridLayout_4.setSpacing(0)
        self.gridLayout_4.setObjectName("gridLayout_4")
        self.frame_image_average = QtWidgets.QFrame(self.tab_image_average)
        self.frame_image_average.setFrameShape(QtWidgets.QFrame.StyledPanel)
        self.frame_image_average.setFrameShadow(QtWidgets.QFrame.Raised)
        self.frame_image_average.setObjectName("frame_image_average")
        self.gridLayout_6 = QtWidgets.QGridLayout(self.frame_image_average)
        self.gridLayout_6.setObjectName("gridLayout_6")

        # 区域高度h标签
        self.label_image_average_h = QtWidgets.QLabel(self.frame_image_average)
        self.label_image_average_h.setObjectName("label_image_average_h")
        self.gridLayout_6.addWidget(self.label_image_average_h, 5, 0, 1, 1)
        # 区域y坐标框
        self.plainTextEdit_image_average_y = QtWidgets.QPlainTextEdit(self.frame_image_average)
        self.plainTextEdit_image_average_y.setMinimumSize(QtCore.QSize(0, 0))
        self.plainTextEdit_image_average_y.setMaximumSize(QtCore.QSize(16777215, 25))
        self.plainTextEdit_image_average_y.setObjectName("plainTextEdit_image_average_y")
        self.gridLayout_6.addWidget(self.plainTextEdit_image_average_y, 3, 1, 1, 1)
        # 区域宽w框
        self.plainTextEdit_image_average_w = QtWidgets.QPlainTextEdit(self.frame_image_average)
        self.plainTextEdit_image_average_w.setMaximumSize(QtCore.QSize(16777215, 25))
        self.plainTextEdit_image_average_w.setObjectName("plainTextEdit_image_average_w")
        self.gridLayout_6.addWidget(self.plainTextEdit_image_average_w, 4, 1, 1, 1)
        # 区域x坐标标签
        self.label_image_average_x = QtWidgets.QLabel(self.frame_image_average)
        self.label_image_average_x.setMaximumSize(QtCore.QSize(80, 16777215))
        self.label_image_average_x.setObjectName("label_image_average_x")
        self.gridLayout_6.addWidget(self.label_image_average_x, 1, 0, 1, 1)
        # 区域高h框
        self.plainTextEdit_image_average_h = QtWidgets.QPlainTextEdit(self.frame_image_average)
        self.plainTextEdit_image_average_h.setMaximumSize(QtCore.QSize(16777215, 25))
        self.plainTextEdit_image_average_h.setObjectName("plainTextEdit_image_average_h")
        self.gridLayout_6.addWidget(self.plainTextEdit_image_average_h, 5, 1, 1, 1)
        # 区域宽w标签
        self.label_image_average_w = QtWidgets.QLabel(self.frame_image_average)
        self.label_image_average_w.setObjectName("label_image_average_w")
        self.gridLayout_6.addWidget(self.label_image_average_w, 4, 0, 1, 1)
        # 区域平均光谱曲线图像框
        self.graphicsView_image_average = QtWidgets.QGraphicsView(self.frame_image_average)
        self.graphicsView_image_average.setMinimumSize(QtCore.QSize(200, 200))
        self.graphicsView_image_average.setObjectName("graphicsView_image_average")
        self.gridLayout_6.addWidget(self.graphicsView_image_average, 6, 0, 1, 2)
        # 区域x坐标框
        self.plainTextEdit_image_average_x = QtWidgets.QPlainTextEdit(self.frame_image_average)
        self.plainTextEdit_image_average_x.setMinimumSize(QtCore.QSize(0, 0))
        self.plainTextEdit_image_average_x.setMaximumSize(QtCore.QSize(16777215, 25))
        self.plainTextEdit_image_average_x.setObjectName("plainTextEdit_image_average_x")
        self.gridLayout_6.addWidget(self.plainTextEdit_image_average_x, 1, 1, 1, 1)
        # 区域y坐标标签
        self.label_image_average_y = QtWidgets.QLabel(self.frame_image_average)
        self.label_image_average_y.setObjectName("label_image_average_y")
        self.gridLayout_6.addWidget(self.label_image_average_y, 3, 0, 1, 1)
        # 区域按钮
        self.pushButton_quyv = QtWidgets.QPushButton(self.frame_image_average)
        self.pushButton_quyv.setObjectName("pushButton_quyv")
        self.gridLayout_6.addWidget(self.pushButton_quyv, 0, 0, 1, 2)

        self.gridLayout_4.addWidget(self.frame_image_average, 0, 0, 1, 1)
        self.tabWidget_image_pixels_grey_average.addTab(self.tab_image_average, "")
        self.verticalLayout_3.addWidget(self.splitter)
        self.verticalLayout.addWidget(self.frame_image)
        self.image_bar.setWidget(self.dockWidgetContents_image)
        MainWindow.addDockWidget(QtCore.Qt.DockWidgetArea(2), self.image_bar)
        # 图像可视化侧边栏###################################################################################
        # 用户信息栏############################################################
        self.parameter_field = QtWidgets.QDockWidget(MainWindow)
        self.parameter_field.setMinimumSize(QtCore.QSize(200, 101))
        self.parameter_field.setObjectName("parameter_field")
        self.dockWidgetContents = QtWidgets.QWidget()
        self.dockWidgetContents.setObjectName("dockWidgetContents")
        self.gridLayout = QtWidgets.QGridLayout(self.dockWidgetContents)
        self.gridLayout.setContentsMargins(0, 0, 0, 0)
        self.gridLayout.setSpacing(0)
        self.gridLayout.setObjectName("gridLayout")
        self.frame = QtWidgets.QFrame(self.dockWidgetContents)
        self.frame.setFrameShape(QtWidgets.QFrame.StyledPanel)
        self.frame.setFrameShadow(QtWidgets.QFrame.Raised)
        self.frame.setObjectName("frame")
        self.gridLayout_2 = QtWidgets.QGridLayout(self.frame)
        self.gridLayout_2.setObjectName("gridLayout_2")
        self.line_fengexian = QtWidgets.QFrame(self.frame)
        self.line_fengexian.setFrameShape(QtWidgets.QFrame.HLine)
        self.line_fengexian.setFrameShadow(QtWidgets.QFrame.Sunken)
        self.line_fengexian.setObjectName("line_fengexian")
        self.gridLayout_2.addWidget(self.line_fengexian, 1, 0, 1, 2)
        self.label_rizhi = QtWidgets.QLabel(self.frame)
        self.label_rizhi.setMaximumSize(QtCore.QSize(16777215, 20))
        self.label_rizhi.setObjectName("label_rizhi")
        self.gridLayout_2.addWidget(self.label_rizhi, 5, 0, 1, 2)
        self.label_huanying = QtWidgets.QLabel(self.frame)
        self.label_huanying.setObjectName("label_huanying")
        self.gridLayout_2.addWidget(self.label_huanying, 0, 0, 1, 1)
        self.label_xinxi = QtWidgets.QLabel(self.frame)
        self.label_xinxi.setObjectName("label_xinxi")
        self.gridLayout_2.addWidget(self.label_xinxi, 2, 0, 1, 2)
        self.textEdit_rizhi = QtWidgets.QTextEdit(self.frame)
        self.textEdit_rizhi.setObjectName("textEdit_rizhi")
        self.gridLayout_2.addWidget(self.textEdit_rizhi, 6, 0, 1, 2)
        self.lineEdit_yonghu = QtWidgets.QLineEdit(self.frame)
        self.lineEdit_yonghu.setObjectName("lineEdit_yonghu")
        self.gridLayout_2.addWidget(self.lineEdit_yonghu, 0, 1, 1, 1)
        self.pushButton_tuichu = QtWidgets.QPushButton(self.frame)
        self.pushButton_tuichu.setObjectName("pushButton_tuichu")
        self.gridLayout_2.addWidget(self.pushButton_tuichu, 8, 0, 1, 2)
        self.textEdit_xinxi = QtWidgets.QTextEdit(self.frame)
        self.textEdit_xinxi.setObjectName("textEdit_xinxi")
        self.gridLayout_2.addWidget(self.textEdit_xinxi, 3, 0, 1, 2)
        self.pushButton_guanli = QtWidgets.QPushButton(self.frame)
        self.pushButton_guanli.setObjectName("pushButton_guanli")
        self.gridLayout_2.addWidget(self.pushButton_guanli, 4, 0, 1, 2)
        self.gridLayout.addWidget(self.frame, 0, 0, 1, 1)
        self.parameter_field.setWidget(self.dockWidgetContents)
        MainWindow.addDockWidget(QtCore.Qt.DockWidgetArea(1), self.parameter_field)
#########################################################################################################################
        # 文件-打开RGB
        self.action_file_open_RGB = QtWidgets.QAction(MainWindow)
        self.action_file_open_RGB.setObjectName("action_file_open_RGB")
        # 文件-打开-hsi格式
        self.action_file_open_HSI = QtWidgets.QAction(MainWindow)
        self.action_file_open_HSI.setObjectName("action_file_open_HSI")
        # 文件-保存
        self.action_file_save = QtWidgets.QAction(MainWindow)
        self.action_file_save.setObjectName("action_file_save")
        # 预处理
        self.action_edite_preprocessing = QtWidgets.QAction(MainWindow)
        self.action_edite_preprocessing.setObjectName("action_edite_preprocessing")
        # 图像可视化栏
        self.action_view_image_bar = QtWidgets.QAction(MainWindow)
        self.action_view_image_bar.setObjectName("action_view_image_bar")
        # 五个参数栏
        self.action_view_parameter_field = QtWidgets.QAction(MainWindow)
        self.action_view_parameter_field.setObjectName("action_view_parameter_field")
        # 图像格式转换按钮
        self.action_edite_segmentation = QtWidgets.QAction(MainWindow)
        self.action_edite_segmentation.setObjectName("action_edite_segmentation")
        self.action_help_word = QtWidgets.QAction(MainWindow)
        self.action_help_word.setObjectName("action_help_word")
        self.action_help_QA = QtWidgets.QAction(MainWindow)
        self.action_help_QA.setObjectName("action_help_QA")
        # 提肛
        self.action_help_kissmyass = QtWidgets.QAction(MainWindow)
        self.action_help_kissmyass.setObjectName("action_help_kissmyass")
        # 新改的参数可视化
        self.action_Mean_Dice = QtWidgets.QAction(MainWindow)
        self.action_Mean_Dice.setObjectName("action_Mean_Dice")
        self.action_Mean_lou = QtWidgets.QAction(MainWindow)
        self.action_Mean_lou.setObjectName("action_Mean_lou")
        self.action_Precision_Pre = QtWidgets.QAction(MainWindow)
        self.action_Precision_Pre.setObjectName("action_Precision_Pre")
        self.action_Recall_Rec = QtWidgets.QAction(MainWindow)
        self.action_Recall_Rec.setObjectName("action_Recall_Rec")
        self.action_Accuracy_Acc = QtWidgets.QAction(MainWindow)
        self.action_Accuracy_Acc.setObjectName("action_Accuracy_Acc")
        self.action_baocun = QtWidgets.QAction(MainWindow)
        self.action_baocun.setObjectName("action_baocun")

        # 新改的可自选模型1/2
        self.fenge_m1 = QtWidgets.QAction(MainWindow)
        self.fenge_m1.setObjectName("fenge_m1")
        # self.fenge_m2 = QtWidgets.QAction(MainWindow)
        # self.fenge_m2.setObjectName("fenge_m2")
        self.menu_file_open.addAction(self.action_file_open_RGB)
        self.menu_file_open.addAction(self.action_file_open_HSI)
        self.menu_file.addAction(self.menu_file_open.menuAction())
        self.menu_file.addAction(self.action_file_save)
        # 预处理
        self.menu_edite.addAction(self.action_edite_preprocessing)#图像空白预处理窗口
        self.menu_edite.addAction(self.action_edite_segmentation)#图像格式转换窗口
        # 头部栏的可视化按钮
        self.menu_view.addAction(self.action_view_image_bar)
        # 头部栏的参数按钮
        self.menu_view.addAction(self.action_view_parameter_field)

        self.menu_help.addAction(self.action_help_word)
        self.menu_help.addAction(self.action_help_QA)
        # 提肛
        self.menu_help.addAction(self.action_help_kissmyass)
        # 新改的####
        self.menu_zhibiao.addAction(self.action_Mean_Dice)
        self.menu_zhibiao.addAction(self.action_Mean_lou)
        self.menu_zhibiao.addAction(self.action_Precision_Pre)
        self.menu_zhibiao.addAction(self.action_Recall_Rec)
        self.menu_zhibiao.addAction(self.action_Accuracy_Acc)
        self.menu_zhibiao.addAction(self.action_baocun)
        self.menu_fenge.addAction(self.fenge_m1)
        # self.menu_fenge.addAction(self.fenge_m2)
        self.menu_analysis.addAction(self.menu_fenge.menuAction())
        self.menu_analysis.addAction(self.menu_zhibiao.menuAction())
        # ######
        self.menubar.addAction(self.menu_file.menuAction())
        self.menubar.addAction(self.menu_edite.menuAction())
        self.menubar.addAction(self.menu_analysis.menuAction())
        self.menubar.addAction(self.menu_view.menuAction())
        self.menubar.addAction(self.menu_help.menuAction())

        self.retranslateUi(MainWindow)
        self.tabWidget_image_pixels_grey_average.setCurrentIndex(2)
        QtCore.QMetaObject.connectSlotsByName(MainWindow)

    def retranslateUi(self, MainWindow):
        _translate = QtCore.QCoreApplication.translate
        MainWindow.setWindowTitle(_translate("MainWindow", "显微高光谱图像分割系统"))
        self.menu_file.setTitle(_translate("MainWindow", "文件"))
        self.menu_file_open.setTitle(_translate("MainWindow", "打开"))
        self.menu_edite.setTitle(_translate("MainWindow", "预处理"))
        self.menu_view.setTitle(_translate("MainWindow", "视图"))
        self.menu_help.setTitle(_translate("MainWindow", "帮助"))
        self.menu_analysis.setTitle(_translate("MainWindow", "分析"))
        self.menu_zhibiao.setTitle(_translate("MainWindow", "分割指标可视化"))
        self.menu_fenge.setTitle(_translate("MainWindow", "图像分割"))
        self.label_image_hdr_data.setText(_translate("MainWindow", "图像基础数据："))
        self.label_zft.setText(_translate("MainWindow", "光谱图象直方图"))
        self.label_image_pixels_x.setText(_translate("MainWindow", "像素坐标x："))
        self.label_image_pixels_y.setText(_translate("MainWindow", "像素坐标y："))
        self.pushButton_dandian.setText(_translate("MainWindow", "单点像素光谱曲线"))
        self.tabWidget_image_pixels_grey_average.setTabText(self.tabWidget_image_pixels_grey_average.indexOf(self.tab_image_pixels), _translate("MainWindow", "单点像素光谱曲线"))
        self.label_image_grey_band.setText(_translate("MainWindow", "波段："))
        self.tabWidget_image_pixels_grey_average.setTabText(self.tabWidget_image_pixels_grey_average.indexOf(self.tab_image_grey), _translate("MainWindow", "单波段灰度光谱图象"))
        self.label_image_average_h.setText(_translate("MainWindow", "区域高度（像素）："))
        self.label_image_average_x.setText(_translate("MainWindow", "起始点x坐标："))
        self.label_image_average_w.setText(_translate("MainWindow", "区域宽度（像素）："))
        self.label_image_average_y.setText(_translate("MainWindow", "起始点y坐标："))
        self.pushButton_quyv.setText(_translate("MainWindow", "区域平均光谱曲线"))
        self.tabWidget_image_pixels_grey_average.setTabText(self.tabWidget_image_pixels_grey_average.indexOf(self.tab_image_average), _translate("MainWindow", "区域平均光谱曲线"))
        self.label_rizhi.setText(_translate("MainWindow", "用户日志："))
        self.label_huanying.setText(_translate("MainWindow", "欢迎你，"))
        self.label_xinxi.setText(_translate("MainWindow", "用户信息："))
        self.pushButton_tuichu.setText(_translate("MainWindow", "退出登录"))
        self.pushButton_guanli.setText(_translate("MainWindow", "管理"))

        self.action_file_open_RGB.setText(_translate("MainWindow", "RGB "))
        self.action_file_open_HSI.setText(_translate("MainWindow", "HSI"))
        self.action_file_save.setText(_translate("MainWindow", "保存"))
        # 预处理
        self.action_edite_preprocessing.setText(_translate("MainWindow", "预处理"))
        self.action_edite_segmentation.setText(_translate("MainWindow", "图像格式转换"))
        self.action_view_image_bar.setText(_translate("MainWindow", "基本处理栏"))
        self.action_view_parameter_field.setText(_translate("MainWindow", "用户信息栏"))
        self.action_help_word.setText(_translate("MainWindow", "用户文档"))
        self.action_help_QA.setText(_translate("MainWindow", "用户问答"))
        # 新改的
        self.action_Mean_Dice.setText(_translate("MainWindow", "平均骰子系数(Mean Dice)"))
        self.action_Mean_lou.setText(_translate("MainWindow", "平均交并比(Mean lou)"))
        self.action_Precision_Pre.setText(_translate("MainWindow", "精确率(Precision,Pre)"))
        self.action_Recall_Rec.setText(_translate("MainWindow", "召回率(Recall, Rec)"))
        self.action_Accuracy_Acc.setText(_translate("MainWindow", "准确率(Accuracy, Acc)"))
        self.action_baocun.setText(_translate("MainWindow", "保存模型训练参数"))
        self.fenge_m1.setText(_translate("MainWindow", "HSI"))
        # self.fenge_m2.setText(_translate("MainWindow", "RGB"))
        # 提肛
        self.action_help_kissmyass.setText(_translate("MainWindow", "神秘按钮"))

def main():
    app = QApplication(sys.argv)
    window = MyMainWindow()  # 创建主窗口
    window.show()  # 显示窗口
    sys.exit(app.exec_())  # 进入主事件循环
if __name__ == "__main__":
    main()