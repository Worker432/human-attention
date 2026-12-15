#!/bin/zsh
cd -- "${0:A:h}"
exec .venv/bin/python -u live_camera_app.py
