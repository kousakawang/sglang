#!/usr/bin/env python3
"""Compatibility entry point; business validation now belongs to test_and_summary.

Historical frozen executed_tools/ copies are unchanged. New runs should call
sop_dev/test_and_summary/scripts/run_business.py directly.
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'test_and_summary' / 'scripts'))
from run_business import main, summarize

if __name__ == '__main__':
    main()
