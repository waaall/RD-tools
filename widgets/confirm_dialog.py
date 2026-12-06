from __future__ import annotations

from math import ceil

from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QFont, QTextBlockFormat, QTextCharFormat, QTextCursor, QTextOption
from PySide6.QtWidgets import QApplication, QDialog, QSizePolicy
from qfluentwidgets import MessageBoxBase, SubtitleLabel, TextEdit


class DialogTextEdit(TextEdit):
    def __init__(self, parent):
        super().__init__(parent)
        self.setReadOnly(True)
        self.setWordWrapMode(QTextOption.WrapAtWordBoundaryOrAnywhere)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Preferred)
        self.setMaximumHeight(440)
        self.document().documentLayout().documentSizeChanged.connect(self.updateGeometry)

    def sizeHint(self):
        height = ceil(self.document().size().height()) + 2 * self.frameWidth()
        return QSize(520, min(height, self.maximumHeight()))


class ScrollableMessageBox(MessageBoxBase):
    def __init__(self, title: str, parent):
        super().__init__(parent=parent.window())
        self.widget.setMaximumWidth(680)
        self.viewLayout.setContentsMargins(20, 16, 20, 12)
        self.buttonGroup.setFixedHeight(60)
        self.buttonLayout.setContentsMargins(20, 12, 20, 12)

        self.title_label = SubtitleLabel(title, self.widget)
        self.title_label.setTextFormat(Qt.PlainText)
        self.title_label.setWordWrap(True)
        self.viewLayout.addWidget(self.title_label)

        self.content_view = DialogTextEdit(self.widget)
        self.viewLayout.addWidget(self.content_view, stretch=1)

    def add_text(self, text: str, *, heading: bool = False):
        document = self.content_view.document()
        cursor = QTextCursor(document)
        cursor.movePosition(QTextCursor.End)
        char_format = QTextCharFormat()
        if heading:
            char_format.setFontWeight(QFont.DemiBold)
        if not document.isEmpty():
            block_format = QTextBlockFormat()
            if heading:
                block_format.setTopMargin(10)
            cursor.insertBlock(block_format, char_format)
        cursor.insertText(text, char_format)

    def showEvent(self, event):
        self.content_view.moveCursor(QTextCursor.Start)
        super().showEvent(event)


class TaskExecutionConfirmDialog(ScrollableMessageBox):
    def __init__(
        self,
        task_title: str,
        selected_dirs: list[str],
        settings_lines: list[str] | None = None,
        parent=None,
    ):
        dialog_parent = parent or QApplication.activeWindow()
        if dialog_parent is None:
            raise RuntimeError('TaskExecutionConfirmDialog requires a parent window.')

        super().__init__(self.tr('Run task: {0}').format(task_title), parent=dialog_parent)
        self.title_label.setObjectName('TaskConfirmTitle')
        self.yesButton.setText(self.tr('Run'))
        self.cancelButton.setText(self.tr('Cancel'))

        if settings_lines:
            self.add_text(self.tr('Current settings'), heading=True)
            self.add_text('\n'.join(settings_lines))

        self.add_text(self.tr('Selected folders ({0})').format(len(selected_dirs)), heading=True)
        self.add_text('\n'.join(selected_dirs))

    @classmethod
    def confirm(
        cls,
        task_title: str,
        selected_dirs: list[str],
        settings_lines: list[str] | None = None,
        parent=None,
    ) -> bool:
        dialog = cls(task_title, selected_dirs, settings_lines=settings_lines, parent=parent)
        accepted = dialog.exec() == QDialog.Accepted
        dialog.deleteLater()
        return accepted
