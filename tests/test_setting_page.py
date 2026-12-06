from __future__ import annotations

import json
import os
import tempfile
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QDialog
from qfluentwidgets import PushButton

from core.i18n import LANGUAGE_ZH
from core.settings_schema import build_default_settings_payload
from main import AppController
from modules.app_settings import AppSettings
from ui.task_ui_registry import build_task_descriptors
from widgets.confirm_dialog import ScrollableMessageBox
from widgets.setting_page import SettingWindow


class SettingPageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._app = QApplication.instance() or QApplication([])

    def setUp(self):
        self._home_backup = os.environ.get("HOME")
        self._temp_home = tempfile.TemporaryDirectory()
        os.environ["HOME"] = self._temp_home.name
        self.user_settings_file = os.path.join(
            self._temp_home.name,
            "Develop",
            "RD-tools-configs",
            "settings.json",
        )

    def tearDown(self):
        if self._home_backup is None:
            os.environ.pop("HOME", None)
        else:
            os.environ["HOME"] = self._home_backup
        self._temp_home.cleanup()

    def test_warning_banner_is_visible_when_user_config_is_invalid(self):
        os.makedirs(os.path.dirname(self.user_settings_file), exist_ok=True)
        with open(self.user_settings_file, "w", encoding="utf-8") as fh:
            fh.write("{bad json")

        settings = AppSettings()
        window = SettingWindow(settings, build_task_descriptors())

        self.assertFalse(window.config_health_card.isHidden())
        self.assertIn("1", window.config_health_summary.text())

        def check_details(dialog):
            self.assertIn("用户配置", dialog.content_view.toPlainText())
            return QDialog.Rejected

        with patch.object(ScrollableMessageBox, "exec", check_details):
            window.config_health_card.findChild(PushButton).click()

        self.assertTrue(settings.get_config_health().has_issues)
        self.assertTrue(window.has_task_settings("files-renamer"))
        window.deleteLater()

    def test_reset_defaults_button_rebuilds_user_settings_file(self):
        os.makedirs(os.path.dirname(self.user_settings_file), exist_ok=True)
        with open(self.user_settings_file, "w", encoding="utf-8") as fh:
            fh.write("{bad json")

        settings = AppSettings()
        window = SettingWindow(settings, build_task_descriptors())

        with (
            patch.object(ScrollableMessageBox, "exec", return_value=QDialog.Accepted),
            patch("widgets.setting_page.MessageBox.exec", return_value=QDialog.Accepted),
        ):
            window.config_health_card.findChild(PushButton).click()

        with open(self.user_settings_file, "r", encoding="utf-8") as fh:
            payload = json.load(fh)

        self.assertEqual(payload, build_default_settings_payload())
        self.assertFalse(window.settings.get_config_health().has_issues)
        self.assertTrue(window.config_health_card.isHidden())
        window.deleteLater()

    def test_set_task_descriptors_preserves_general_selection(self):
        settings = AppSettings()
        window = SettingWindow(settings, build_task_descriptors())
        window._switch_panel(window.general_view, 'general')
        window.general_view.ensure_selection()

        before = window.general_view.nav_list.currentItem()
        self.assertIsNotNone(before)
        before_key = before.data(Qt.UserRole)

        window.set_task_descriptors(build_task_descriptors())

        after = window.general_view.nav_list.currentItem()
        self.assertIsNotNone(after)
        self.assertEqual(after.data(Qt.UserRole), before_key)
        window.deleteLater()

    def test_task_option_labels_use_json_key_for_translation(self):
        settings = AppSettings()

        with patch(
            "widgets.setting_page.translate_option_label",
            side_effect=lambda setting_key, value: f"{setting_key}:{value}",
        ) as mocked_translate:
            window = SettingWindow(settings, build_task_descriptors())
            window.open_task_settings("files-renamer")

        calls = [(args[0], args[1]) for args, _kwargs in mocked_translate.call_args_list]
        self.assertIn(("mode", "prefix"), calls)
        self.assertNotIn(("rename_mode", "prefix"), calls)
        window.deleteLater()

    def test_language_change_is_saved_without_rebuilding_window(self):
        controller = AppController(self._app)
        controller.start()
        original_window = controller.window

        try:
            with patch.object(controller, "_build_window", wraps=controller._build_window) as mocked_build:
                controller._change_language(LANGUAGE_ZH)

            mocked_build.assert_not_called()
            self.assertIs(controller.window, original_window)
            self.assertEqual(controller.settings.language, LANGUAGE_ZH)
        finally:
            controller.window.close()
            controller.window.deleteLater()
