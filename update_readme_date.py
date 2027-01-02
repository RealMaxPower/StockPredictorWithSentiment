#!/usr/bin/env python3
"""
Script to update the README.md file with the current last Friday date.
This ensures the README always shows the most recent Friday for stock analysis examples.
"""

import re
import sys
from datetime import datetime, timedelta
from pathlib import Path

# Resolve README relative to this script, not the current working directory,
# so the tool works regardless of where it is invoked from.
README_PATH = Path(__file__).resolve().parent / "README.md"

# Matches the example command's end date, e.g. "--end   2025-08-29 \"
END_DATE_PATTERN = r"--end\s+\d{4}-\d{2}-\d{2}\s+\\"


def get_last_friday() -> str:
    """Calculate the last Friday on or before today (YYYY-MM-DD)."""
    today = datetime.now()
    days_since_friday = (today.weekday() - 4) % 7
    last_friday = today - timedelta(days=days_since_friday)
    return last_friday.strftime("%Y-%m-%d")


def _rewrite_readme() -> bool:
    """Write the last Friday into README.md; True if it changed. Raises ``OSError``."""
    last_friday = get_last_friday()
    content = README_PATH.read_text(encoding="utf-8")

    # Use a callable replacement so re.sub does not interpret the trailing
    # backslash in the example command as an escape sequence.
    replacement = f"--end   {last_friday} \\"
    updated_content, n_subs = re.subn(END_DATE_PATTERN, lambda _m: replacement, content)

    if n_subs == 0:
        print(
            f"Warning: no '--end <date>' pattern found in {README_PATH.name}; nothing was updated.",
            file=sys.stderr,
        )
        return False

    if updated_content == content:
        print(f"README.md already up to date (last Friday: {last_friday}).")
        return False

    README_PATH.write_text(updated_content, encoding="utf-8")
    print(f"Updated README.md with last Friday date: {last_friday} ({n_subs} replacement(s)).")
    return True


def main() -> int:
    """
    Update the README and return the exit code.

    Non-zero only on hard failure (could not read or write the file). A README that is
    already current, or has no matching command, still exits 0 so it does not break
    opportunistic CI hooks.
    """
    try:
        _rewrite_readme()
    except OSError as exc:
        print(f"Error: could not update {README_PATH}: {exc}", file=sys.stderr)
        return 1
    return 0


def update_readme() -> bool:
    """Update README.md; True if it changed, False if not or if it could not be updated."""
    try:
        return _rewrite_readme()
    except OSError as exc:
        print(f"Error: could not update {README_PATH}: {exc}", file=sys.stderr)
        return False


if __name__ == "__main__":
    sys.exit(main())
