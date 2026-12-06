from __future__ import annotations

import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QPoint, QRect
from PySide6.QtWidgets import QApplication, QWidget

from widgets.confirm_dialog import TaskExecutionConfirmDialog


class TaskExecutionConfirmDialogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._app = QApplication.instance() or QApplication([])

    def test_buttons_remain_visible_when_preview_scrolls(self):
        parent = QWidget()
        parent.resize(420, 260)
        parent.show()
        long_name = "x" * 240
        folders = [long_name, *(f"folder {index}" for index in range(60))]
        dialog = TaskExecutionConfirmDialog("Batch Rename", folders, ["Mode: Prefix"], parent)
        self.addCleanup(parent.deleteLater)
        self.addCleanup(dialog.hide)
        dialog.show()
        self._app.processEvents()

        for button in (dialog.yesButton, dialog.cancelButton):
            self.assertTrue(button.isVisible())
            button_rect = QRect(button.mapTo(dialog, QPoint()), button.size())
            self.assertTrue(parent.rect().contains(button_rect))

        self.assertGreater(dialog.content_view.verticalScrollBar().maximum(), 0)
        self.assertEqual(dialog.content_view.cursorForPosition(QPoint()).blockNumber(), 0)
        self.assertEqual(dialog.content_view.horizontalScrollBar().maximum(), 0)
        self.assertIn(long_name, dialog.content_view.toPlainText())
