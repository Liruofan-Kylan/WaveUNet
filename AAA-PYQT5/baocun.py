import sys
import os
from PyQt5 import QtCore, QtGui, QtWidgets
from PyQt5.QtGui import QImage
from PyQt5.QtWidgets import QApplication, QMainWindow, QFileDialog

class MyMainWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.ui = Ui_MainWindow()
        self.ui.setupUi(self)

        self.images = {}  # 用于存储传递的图像数据

        # 连接信号
        main_window = QApplication.instance().activeWindow()  # 获取当前活动的主窗口
        if main_window:
            main_window.send_image_signal.connect(self.update_checkboxes)

        # 禁用复选框
        self.ui.checkBox_zhu_weicai.setEnabled(False)
        self.ui.checkBox_ji_zhifang.setEnabled(False)
        self.ui.checkBox_ji_dandian.setEnabled(False)
        self.ui.checkBox_ji_danboduan.setEnabled(False)
        self.ui.checkBox_ji_pingjun.setEnabled(False)

        # 连接按钮点击事件
        self.ui.pushButton_xuanze.clicked.connect(self.select_save_folder)
        self.ui.pushButton_baocun.clicked.connect(self.save_images)

    def update_checkboxes(self, image_name, image):
        """当接收到图像信号时，启用对应复选框，并存储图像"""
        print(f"Received {image_name}")  # 调试用，确保信号传递
        if not image.isNull():
            # 存储图像
            self.images[image_name] = image

            # 复选框对应的控件映射
            checkboxes = {
                "graphicsView_master": self.ui.checkBox_zhu_weicai,
                "graphicsView_zft": self.ui.checkBox_ji_zhifang,
                "xiangsudian_image_pixels": self.ui.checkBox_ji_dandian,
                "graphicsView_image_grey": self.ui.checkBox_ji_danboduan,
                "graphicsView_image_average": self.ui.checkBox_ji_pingjun,
            }
            if image_name in checkboxes:
                checkboxes[image_name].setEnabled(True)

    def select_save_folder(self):
        """弹出文件夹选择对话框，并在 lineEdit_baocun 显示选择的路径"""
        folder = QFileDialog.getExistingDirectory(self, "选择保存文件夹")
        if folder:
            self.ui.lineEdit_baocun.setText(folder)  # 更新文本框显示

    def save_images(self):
        """根据复选框状态，将选中的图像保存到选择的文件夹"""
        save_folder = self.ui.lineEdit_baocun.text()
        if not save_folder:
            QtWidgets.QMessageBox.warning(self, "错误", "请先选择保存路径！")
            return

        # 检查并保存已选中的图像
        image_mapping = {
            "graphicsView_master": self.ui.checkBox_zhu_weicai,
            "graphicsView_zft": self.ui.checkBox_ji_zhifang,
            "xiangsudian_image_pixels": self.ui.checkBox_ji_dandian,
            "graphicsView_image_grey": self.ui.checkBox_ji_danboduan,
            "graphicsView_image_average": self.ui.checkBox_ji_pingjun,
        }

        saved_images = 0
        for image_name, checkbox in image_mapping.items():
            if checkbox.isChecked():
                if self.save_image(image_name, save_folder):
                    saved_images += 1

        if saved_images > 0:
            QtWidgets.QMessageBox.information(self, "成功", f"成功保存 {saved_images} 张图片！")
        else:
            QtWidgets.QMessageBox.warning(self, "错误", "未选中任何图像进行保存！")

    def save_image(self, image_name, folder):
        """获取图像并保存到本地"""
        image = self.get_image_from_view(image_name)
        if image and not image.isNull():
            file_path = os.path.join(folder, f"{image_name}.png")
            if image.save(file_path):
                print(f"已保存: {file_path}")
                return True
            else:
                print(f"保存失败: {file_path}")
        return False

    def get_image_from_view(self, image_name):
        """从已存储的图像字典中获取图像"""
        return self.images.get(image_name, QImage())  # 返回存储的图像，或空QImage


class Ui_MainWindow(object):
    def setupUi(self, MainWindow):
        MainWindow.setObjectName("MainWindow")
        MainWindow.resize(514, 413)
        self.centralwidget = QtWidgets.QWidget(MainWindow)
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
        spacerItem = QtWidgets.QSpacerItem(20, 40, QtWidgets.QSizePolicy.Minimum, QtWidgets.QSizePolicy.Expanding)
        self.gridLayout_2.addItem(spacerItem, 5, 1, 1, 1)
        self.pushButton_baocun = QtWidgets.QPushButton(self.frame)
        self.pushButton_baocun.setObjectName("pushButton_baocun")
        self.gridLayout_2.addWidget(self.pushButton_baocun, 15, 3, 1, 1)
        self.checkBox_ji_danboduan = QtWidgets.QCheckBox(self.frame)
        self.checkBox_ji_danboduan.setObjectName("checkBox_ji_danboduan")
        self.gridLayout_2.addWidget(self.checkBox_ji_danboduan, 7, 3, 1, 1)
        self.pushButton_xuanze = QtWidgets.QPushButton(self.frame)
        self.pushButton_xuanze.setObjectName("pushButton_xuanze")
        self.gridLayout_2.addWidget(self.pushButton_xuanze, 13, 3, 1, 1)
        self.label_zhuchuangkou = QtWidgets.QLabel(self.frame)
        self.label_zhuchuangkou.setObjectName("label_zhuchuangkou")
        self.gridLayout_2.addWidget(self.label_zhuchuangkou, 1, 0, 1, 1)
        spacerItem1 = QtWidgets.QSpacerItem(20, 40, QtWidgets.QSizePolicy.Minimum, QtWidgets.QSizePolicy.Expanding)
        self.gridLayout_2.addItem(spacerItem1, 0, 1, 1, 1)
        spacerItem2 = QtWidgets.QSpacerItem(20, 40, QtWidgets.QSizePolicy.Minimum, QtWidgets.QSizePolicy.Expanding)
        self.gridLayout_2.addItem(spacerItem2, 8, 1, 1, 1)
        self.label_jibenchuli = QtWidgets.QLabel(self.frame)
        self.label_jibenchuli.setObjectName("label_jibenchuli")
        self.gridLayout_2.addWidget(self.label_jibenchuli, 7, 0, 1, 1)
        self.checkBox_zhu_weicai = QtWidgets.QCheckBox(self.frame)
        self.checkBox_zhu_weicai.setObjectName("checkBox_zhu_weicai")
        self.gridLayout_2.addWidget(self.checkBox_zhu_weicai, 1, 1, 1, 1)
        self.checkBox_ji_dandian = QtWidgets.QCheckBox(self.frame)
        self.checkBox_ji_dandian.setObjectName("checkBox_ji_dandian")
        self.gridLayout_2.addWidget(self.checkBox_ji_dandian, 7, 1, 1, 1)
        spacerItem3 = QtWidgets.QSpacerItem(20, 40, QtWidgets.QSizePolicy.Minimum, QtWidgets.QSizePolicy.Expanding)
        self.gridLayout_2.addItem(spacerItem3, 12, 1, 1, 1)
        self.checkBox_ji_pingjun = QtWidgets.QCheckBox(self.frame)
        self.checkBox_ji_pingjun.setObjectName("checkBox_ji_pingjun")
        self.gridLayout_2.addWidget(self.checkBox_ji_pingjun, 9, 1, 1, 1)
        spacerItem4 = QtWidgets.QSpacerItem(20, 40, QtWidgets.QSizePolicy.Minimum, QtWidgets.QSizePolicy.Expanding)
        self.gridLayout_2.addItem(spacerItem4, 16, 1, 1, 1)
        self.lineEdit_baocun = QtWidgets.QLineEdit(self.frame)
        self.lineEdit_baocun.setObjectName("lineEdit_baocun")
        self.gridLayout_2.addWidget(self.lineEdit_baocun, 13, 0, 1, 2)
        self.checkBox_ji_zhifang = QtWidgets.QCheckBox(self.frame)
        self.checkBox_ji_zhifang.setObjectName("checkBox_ji_zhifang")
        self.gridLayout_2.addWidget(self.checkBox_ji_zhifang, 9, 3, 1, 1)
        self.gridLayout.addWidget(self.frame, 0, 0, 1, 1)
        MainWindow.setCentralWidget(self.centralwidget)

        self.retranslateUi(MainWindow)
        QtCore.QMetaObject.connectSlotsByName(MainWindow)

    def retranslateUi(self, MainWindow):
        _translate = QtCore.QCoreApplication.translate
        MainWindow.setWindowTitle(_translate("MainWindow", "MainWindow"))
        self.pushButton_baocun.setText(_translate("MainWindow", "保存"))
        self.checkBox_ji_danboduan.setText(_translate("MainWindow", "单波段灰度光谱图象"))
        self.pushButton_xuanze.setText(_translate("MainWindow", "选择路径"))
        self.label_zhuchuangkou.setToolTip(_translate("MainWindow", "<html><head/><body><p><span style=\" font-size:12pt; font-weight:600;\">主窗口</span></p></body></html>"))
        self.label_zhuchuangkou.setText(_translate("MainWindow", "主窗口："))
        self.label_jibenchuli.setText(_translate("MainWindow", "基本处理栏："))
        self.checkBox_zhu_weicai.setText(_translate("MainWindow", "伪彩色图像"))
        self.checkBox_ji_dandian.setText(_translate("MainWindow", "单点像素光谱曲线"))
        self.checkBox_ji_pingjun.setText(_translate("MainWindow", "平均区域光谱曲线"))
        self.checkBox_ji_zhifang.setText(_translate("MainWindow", "光谱图象直方图"))

def main():
    app = QApplication(sys.argv)
    window = MyMainWindow()  # 创建主窗口
    window.show()  # 显示窗口
    sys.exit(app.exec_())  # 进入主事件循环

if __name__ == "__main__":
    main()
