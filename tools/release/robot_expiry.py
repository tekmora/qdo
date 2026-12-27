"""Report how long the Harbor robot of the chart copy stays valid.

The date is a variable, not a secret. A missing or malformed date fails like an expired one.
"""

from __future__ import annotations

import argparse
import datetime
import re
import sys

WARN_DAYS = 14


def days_left(expires: str, today: datetime.date) -> int:
    """Return the days from today to an ISO date (YYYY-MM-DD), negative when it has passed."""
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", expires, re.ASCII):
        raise ValueError(f"expected YYYY-MM-DD, got {expires!r}")
    return (datetime.date.fromisoformat(expires) - today).days


def check(expires: str, today: datetime.date, *, strict: bool) -> tuple[int, str]:
    """Return exit code and message; strict also fails inside the warning time."""
    try:
        left = days_left(expires, today)
    except ValueError as error:
        return 1, f"::error::robot expiry date is not usable: {error}"
    if left <= 0:
        return 1, f"::error::the Harbor robot expired on {expires}; renew it"
    if left <= WARN_DAYS:
        level = "error" if strict else "warning"
        return int(strict), f"::{level}::the Harbor robot expires on {expires}, in {left} days; renew it"
    return 0, f"the Harbor robot expires on {expires}, in {left} days"


def main(argv: list[str] | None = None) -> int:
    """Run the check from the command line."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--expires", required=True, help="day on which the robot expires, YYYY-MM-DD")
    parser.add_argument("--strict", action="store_true", help=f"fail {WARN_DAYS} days before that day")
    args = parser.parse_args(argv)
    code, message = check(args.expires, datetime.datetime.now(datetime.UTC).date(), strict=args.strict)
    print(message)
    return code


if __name__ == "__main__":
    sys.exit(main())
