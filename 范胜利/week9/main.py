#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""兼容入口：python main.py "问题"（等价于 python -m agent）。"""
from agent.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
