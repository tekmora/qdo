"""Tests for the expiry check of the Harbor robot."""

from __future__ import annotations

import contextlib
import datetime
import io
import pathlib
import re
import unittest

import robot_expiry

TODAY = datetime.date(2027, 1, 1)
REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]


class RobotExpiryTests(unittest.TestCase):
    """The date decides between silence, a warning and a failure."""

    def test_boundaries_of_the_warning_time(self) -> None:
        """15 days pass, 14 days warn, the day itself and later fail."""
        cases = (
            ("2027-01-16", 0, 0, ""),
            ("2027-01-15", 0, 1, "::warning::"),
            ("2027-01-02", 0, 1, "::warning::"),
            ("2027-01-01", 1, 1, "::error::"),
            ("2026-12-31", 1, 1, "::error::"),
        )
        for expires, release, weekly, start in cases:
            with self.subTest(expires):
                code, message = robot_expiry.check(expires, TODAY, strict=False)
                self.assertEqual(code, release)
                self.assertTrue(message.startswith(start or "the Harbor robot expires"), message)
                self.assertEqual(robot_expiry.check(expires, TODAY, strict=True)[0], weekly)

    def test_planted_missing_or_malformed_date_fails(self) -> None:
        """A date that cannot be read never passes."""
        for expires in ("", "never", "20270401", "2027-13-01", "2027-02-30", "2027-04-01T00:00", " 2027-04-01"):
            for strict in (False, True):
                with self.subTest(expires=expires, strict=strict):
                    self.assertEqual(robot_expiry.check(expires, TODAY, strict=strict)[0], 1)

    def test_command_line_returns_the_exit_code(self) -> None:
        """main passes the code of the check on."""
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(robot_expiry.main(["--expires", "2020-01-01"]), 1)
            self.assertEqual(robot_expiry.main(["--strict", "--expires", "9999-01-01"]), 0)

    def test_weekly_workflow_is_strict_and_reads_no_secret(self) -> None:
        """The scheduled check fails early and names no secret."""
        text = (REPO_ROOT / ".github" / "workflows" / "chart-mirror-expiry.yml").read_text(encoding="utf-8")
        self.assertIn('robot_expiry.py --strict --expires "$ROBOT_EXPIRES"', text)
        self.assertRegex(text, r"(?m)^  schedule:\n    - cron: \"\d+ \d+ \* \* [0-6]\"$")
        self.assertNotIn("secrets.", text)
        self.assertNotIn("pull_request", text)
        self.assertIn("    if: vars.QDO_HARBOR_MIRROR == 'true'\n", text)
        self.assertIn("    environment: chart-mirror\n", text)
        self.assertIn("          ROBOT_EXPIRES: ${{ vars.HARBOR_ROBOT_EXPIRES }}\n", text)
        used = re.findall(r"uses: (.+)", text)
        self.assertEqual(len(used), 1)
        self.assertRegex(used[0], r"^actions/checkout@[0-9a-f]{40} # v[0-9.]+$")


if __name__ == "__main__":
    unittest.main()
