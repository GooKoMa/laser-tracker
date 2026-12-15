#!/bin/bash
# Start tools/switch_runner.py automatically when the Pi boots (user crontab, no sudo).
#   bash tools/install_autostart.sh            # install (or update)
#   bash tools/install_autostart.sh --remove   # remove
#   bash tools/install_autostart.sh --no-laser # install, tracker runs without the laser
set -e
REPO="$(cd "$(dirname "$0")/.." && pwd)"
TAG="# laser-tracker autostart"
current="$(crontab -l 2>/dev/null | grep -v "$TAG" || true)"

if [ "$1" = "--remove" ]; then
    printf "%s\n" "$current" | sed '/^$/d' | crontab -
    echo "자동 실행 해제됨"
    exit 0
fi

ARGS="$*"
# wait a bit after boot so the camera and GPIO are ready
LINE="@reboot sleep 15 && cd $REPO && /usr/bin/python3 tools/switch_runner.py $ARGS >> /tmp/switch_runner.out 2>&1 $TAG"
{ printf "%s\n" "$current" | sed '/^$/d'; echo "$LINE"; } | crontab -
echo "자동 실행 등록됨:"
crontab -l | grep "$TAG"
