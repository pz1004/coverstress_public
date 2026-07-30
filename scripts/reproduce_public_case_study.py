#!/usr/bin/env python3
"""Compatibility wrapper for the installed case-study reproduction command."""

from __future__ import annotations

import sys

from coverstress.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["reproduce-case-study", *sys.argv[1:]]))
