import sys
import pymysql
import subprocess
from PyQt5 import QtCore, QtGui, QtWidgets
from PyQt5.QtWidgets import QApplication, QMessageBox

# 连接系统主窗口
from main import MyMainWindow as Main

class MyMainWindow(QtWidgets.QMainWindow):
    def __init__(self, username=None, user_info=None):
        super().__init__()
        self.ui = Ui_MainWindow()
        self.ui.setupUi(self)
        # 登录按钮绑定
        self.ui.pushButton_denglu.clicked.connect(self.login)
        # 注册超链接绑定
        self.ui.label_zhuce.linkActivated.connect(self.open_register_window)

        # 如果有用户名和用户信息，则更新界面
        if username and user_info:
            self.username = username
            self.user_info = user_info
            self.ui.lineEdit_yonghu.setText(self.username)
            self.ui.textEdit_xinxi.setText(str(self.user_info))
            self.update_login_history()

    # 数据库登陆查询
    def login(self):
        username = self.ui.lineEdit_yonghu.text().strip()
        password = self.ui.lineEdit_mima.text().strip()

        if not username or not password:
            QMessageBox.warning(self, "警告", "用户名和密码不能为空")
            return

        print(f"输入的用户名: {username}, 密码: {password}")  # 打印输入信息

        # 连接数据库
        try:
            connection = pymysql.connect(
                host="localhost",
                user="root",
                password="Lrf16643763687",  # 这里填写你的 MySQL 密码
                database="user",
                port=3306,
                charset="utf8mb4"
            )
            print("数据库连接成功")  # 打印数据库连接成功信息

            cursor = connection.cursor()
            query = "SELECT * FROM user WHERE name=%s AND mima=%s"
            print(f"执行查询: {query}, 参数: ({username}, {password})")  # 打印 SQL 查询语句和参数
            cursor.execute(query, (username, password))
            result = cursor.fetchone()
            print(f"查询结果: {result}")  # 打印查询返回的结果
            connection.close()

            if result:
                user_info = {
                    "name": result[0],
                    "num": result[1],
                    "mima": result[2],
                    # 假设数据库有其他字段，也可以在此处加上
                }
                self.open_main_window(username, user_info)
            else:
                QMessageBox.warning(self, "失败", "用户名或密码错误")

        except pymysql.MySQLError as e:
            QMessageBox.critical(self, "数据库错误", f"无法连接数据库：\n{str(e)}")
            print(f"数据库错误: {e}")  # 打印数据库错误信息

    # 打开系统主窗口
    def open_main_window(self, username, user_info):
        """打开 main.py 并传递用户信息"""
        self.main_window = Main(username, user_info)  # 传递用户名和用户信息
        self.main_window.show()  # 执行该窗口
        self.close()  # 关闭当前登录窗口

    # 打开注册窗口
    def open_register_window(self):
        """打开注册窗口"""
        # 连接注册窗口
        from zhuce import MyMainWindow as Zhuce
        self.register_window = Zhuce()  # 创建注册窗口
        self.register_window.show()  # 显示注册窗口
        self.close()  # 关闭当前登录窗口

class Ui_MainWindow(object):
    def setupUi(self, MainWindow):
        MainWindow.setObjectName("MainWindow")
        MainWindow.resize(802, 419)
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
        spacerItem = QtWidgets.QSpacerItem(40, 20, QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Minimum)
        self.gridLayout_2.addItem(spacerItem, 9, 0, 1, 1)
        spacerItem1 = QtWidgets.QSpacerItem(20, 40, QtWidgets.QSizePolicy.Minimum, QtWidgets.QSizePolicy.Expanding)
        self.gridLayout_2.addItem(spacerItem1, 11, 0, 1, 1)
        spacerItem2 = QtWidgets.QSpacerItem(20, 40, QtWidgets.QSizePolicy.Minimum, QtWidgets.QSizePolicy.Expanding)
        self.gridLayout_2.addItem(spacerItem2, 2, 0, 1, 1)
        spacerItem3 = QtWidgets.QSpacerItem(20, 40, QtWidgets.QSizePolicy.Minimum, QtWidgets.QSizePolicy.Expanding)
        self.gridLayout_2.addItem(spacerItem3, 8, 0, 1, 1)
        spacerItem4 = QtWidgets.QSpacerItem(40, 20, QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Minimum)
        self.gridLayout_2.addItem(spacerItem4, 9, 2, 1, 1)
        # 密码输入
        self.lineEdit_mima = QtWidgets.QLineEdit(self.frame)
        self.lineEdit_mima.setObjectName("lineEdit_mima")
        self.gridLayout_2.addWidget(self.lineEdit_mima, 7, 0, 1, 3)
        # 用户名输入
        self.lineEdit_yonghu = QtWidgets.QLineEdit(self.frame)
        self.lineEdit_yonghu.setObjectName("lineEdit_yonghu")
        self.gridLayout_2.addWidget(self.lineEdit_yonghu, 4, 0, 1, 3)
        # 欢迎字
        self.label_huanying = QtWidgets.QLabel(self.frame)
        self.label_huanying.setMaximumSize(QtCore.QSize(16777215, 40))
        self.label_huanying.setObjectName("label_huanying")
        self.gridLayout_2.addWidget(self.label_huanying, 0, 1, 1, 1)
        # 登录按钮
        self.pushButton_denglu = QtWidgets.QPushButton(self.frame)
        self.pushButton_denglu.setMaximumSize(QtCore.QSize(16777215, 16777215))
        self.pushButton_denglu.setObjectName("pushButton_denglu")
        self.gridLayout_2.addWidget(self.pushButton_denglu, 9, 1, 1, 1)
        # 注册超链接
        self.label_zhuce = QtWidgets.QLabel(self.frame)
        self.label_zhuce.setMaximumSize(QtCore.QSize(16777215, 20))
        self.label_zhuce.setObjectName("label_zhuce")
        self.gridLayout_2.addWidget(self.label_zhuce, 12, 1, 1, 1)
        spacerItem5 = QtWidgets.QSpacerItem(40, 20, QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Minimum)
        self.gridLayout_2.addItem(spacerItem5, 12, 0, 1, 1)
        spacerItem6 = QtWidgets.QSpacerItem(40, 20, QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Minimum)
        self.gridLayout_2.addItem(spacerItem6, 12, 2, 1, 1)
        # 密码字
        self.label_mima = QtWidgets.QLabel(self.frame)
        self.label_mima.setMaximumSize(QtCore.QSize(16777215, 20))
        self.label_mima.setObjectName("label_mima")
        self.gridLayout_2.addWidget(self.label_mima, 6, 0, 1, 3)
        # 用户字
        self.label_yonghu = QtWidgets.QLabel(self.frame)
        self.label_yonghu.setMaximumSize(QtCore.QSize(16777215, 20))
        self.label_yonghu.setObjectName("label_yonghu")
        self.gridLayout_2.addWidget(self.label_yonghu, 3, 0, 1, 3)
        self.gridLayout.addWidget(self.frame, 0, 0, 1, 1)
        MainWindow.setCentralWidget(self.centralwidget)

        self.retranslateUi(MainWindow)
        QtCore.QMetaObject.connectSlotsByName(MainWindow)

    def retranslateUi(self, MainWindow):
        _translate = QtCore.QCoreApplication.translate
        MainWindow.setWindowTitle(_translate("MainWindow", "MainWindow"))
        self.label_huanying.setText(_translate("MainWindow", "<html><head/><body><p align=\"center\">欢迎使用显微高光谱图像分割系统！</p></body></html>"))
        self.pushButton_denglu.setText(_translate("MainWindow", "登录"))
        self.label_zhuce.setText(_translate("MainWindow",
                                            "<html><head/><body><p align=\"center\">"
                                            "<a href='#' style='text-decoration: underline; color: blue;'>没有账号？点此注册</a>"
                                            "</p></body></html>"))
        self.label_mima.setText(_translate("MainWindow", "密码："))
        self.label_yonghu.setText(_translate("MainWindow", "用户名："))

def main():
    app = QApplication(sys.argv)
    window = MyMainWindow()  # 创建主窗口
    window.show()  # 显示窗口
    sys.exit(app.exec_())  # 进入主事件循环

if __name__ == "__main__":
    main()