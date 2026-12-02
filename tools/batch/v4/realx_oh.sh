#!/bin/bash
# 2026-11-16：A、B 兩組的 OpenHands（B 組用 zephyr-oh-agent:1.55.1-z2-2026-11，見 realx.sh）。Both groups, OpenHands.
S=$(dirname "$0")
printf 'A openhands\nB openhands\n' | xargs -n 2 -P 2 $S/realx.sh
echo "$(date '+%F %T') realx_oh done" >> ~/zephyr-eval-work/v4_realx_jobs.log
