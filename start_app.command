#!/bin/bash
# Mac and Linux: double-click this file, or run it with: bash start_app.command
cd "$(dirname "$0")" || exit 1
if ! command -v python3 > /dev/null; then
  echo "Python 3 is missing. Get it from https://www.python.org/downloads/"
  status=1
else
  python3 run.py "$@"
  status=$?
fi
if [ "$status" -ne 0 ] && [ "$status" -ne 130 ] && [ -t 0 ]; then read -r -p "Press Enter to close. "; fi
exit "$status"
