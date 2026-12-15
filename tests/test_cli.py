"""Tests for the matrilysin command and its dispatch to subcommands.

Run from the repository root:
    uv run python -m unittest discover -s tests -v
"""

import contextlib
import io
import unittest
from unittest import mock

from matrilysin import cli, cue, fetch, plot, trial


class CliTest(unittest.TestCase):
    def test_runs_the_named_command_with_the_rest_of_the_arguments(self) -> None:
        called = mock.Mock()
        with mock.patch.dict(cli.COMMANDS, {"trial": called}):
            cli.main(["trial", "--show", "bb"])
        called.assert_called_once_with(["--show", "bb"])

    def test_help_lists_every_command(self) -> None:
        out = io.StringIO()
        with contextlib.redirect_stdout(out), self.assertRaises(SystemExit) as exit_:
            cli.main(["--help"])
        self.assertEqual(exit_.exception.code, 0)
        for name in cli.COMMANDS:
            self.assertRegex(out.getvalue(), rf"(?m)^  {name}\b")

    def test_no_command_is_a_usage_error(self) -> None:
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as exit_:
            cli.main([])
        self.assertEqual(exit_.exception.code, 2)

    def test_an_unknown_command_is_named_in_the_error(self) -> None:
        err = io.StringIO()
        with contextlib.redirect_stderr(err), self.assertRaises(SystemExit) as exit_:
            cli.main(["frobnicate"])
        self.assertEqual(exit_.exception.code, 2)
        self.assertIn("'frobnicate'", err.getvalue())

    def test_each_commands_help_names_it_as_a_subcommand(self) -> None:
        for name, command in (("fetch", fetch.main), ("trial", trial.main), ("plot", plot.main), ("cue", cue.main)):
            with self.subTest(name):
                out = io.StringIO()
                with contextlib.redirect_stdout(out), self.assertRaises(SystemExit):
                    command(["--help"])
                self.assertIn(f"usage: matrilysin {name}", out.getvalue())


if __name__ == "__main__":
    unittest.main()
