from __future__ import annotations

import unittest

from _fixtures import base_config

from llama_config.core.command import CommandBuilder, format_argv, mask_command
from llama_config.core.export import (
    export_cmd_script,
    export_llama_server,
    export_powershell_script,
    export_shell_script,
)

SECRET = "sk-secret-value"


class CommandFormatTests(unittest.TestCase):
    def test_style_selection_quotes_arguments(self):
        argv = ["llama-server", "-m", "C:/my models/a.gguf", "--api-key", "s'ecret"]
        posix = format_argv(argv, style="posix")
        cmd = format_argv(argv, style="cmd")
        powershell = format_argv(argv, style="powershell")
        self.assertIn("'C:/my models/a.gguf'", posix)
        self.assertIn('"C:/my models/a.gguf"', cmd)
        self.assertTrue(powershell.startswith("& 'llama-server'"))
        self.assertIn("'s''ecret'", powershell)

    def test_invalid_style_raises(self):
        with self.assertRaises(ValueError):
            format_argv(["llama-server"], style="fish")

    def test_mask_command_supports_all_styles(self):
        argv = ["llama-server", "--api-key", SECRET, "--ctx-size", "4096"]
        for style in ("posix", "cmd", "powershell"):
            text = mask_command(argv, style=style)
            self.assertIn("redacted", text)
            self.assertNotIn(SECRET, text)

    def test_preview_uses_requested_style(self):
        config = base_config(api_key=SECRET)
        preview = CommandBuilder().preview(config, style="powershell")
        self.assertTrue(preview.startswith("& "))
        self.assertIn("redacted", preview)
        self.assertNotIn(SECRET, preview)


class ExportFormatTests(unittest.TestCase):
    def test_platform_scripts(self):
        config = base_config(
            model_path="C:/100%/my models/a.gguf",
            server_path="C:/tools/my server/llama-server.exe",
        )
        shell = export_shell_script(config)
        powershell = export_powershell_script(config)
        cmd = export_cmd_script(config)
        self.assertTrue(shell.startswith("#!/usr/bin/env sh\nset -eu\nexec "))
        self.assertTrue(powershell.startswith("# llama-server launcher (PowerShell)\n"))
        self.assertIn("& 'C:/tools/my server/llama-server.exe'", powershell)
        self.assertTrue(cmd.startswith("@echo off\r\n"))
        self.assertIn("\r\n", cmd)
        self.assertIn("100%%", cmd)

    def test_export_style_override(self):
        config = base_config(model_path="C:/my models/a.gguf")
        self.assertIn("'C:/my models/a.gguf'", export_llama_server(config, style="posix"))
        self.assertIn('"C:/my models/a.gguf"', export_llama_server(config, style="cmd"))
        self.assertIn(
            "& 'llama-server'",
            export_llama_server(config, style="powershell"),
        )


if __name__ == "__main__":
    unittest.main()
