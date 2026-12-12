#!/bin/bash
# Run a RoboTwin client script (server + client) with a watchdog. The process group is killed and restarted (the
# client resumes) if its log does not change for $STALL seconds, or if the client crashes (last "=== client exit N"
# with N != 0, e.g. Vulkan ErrorDeviceLost, exit 134). Finished = the LAST client exit line of this run reads 0.
# At most $ATTEMPTS starts (>= 30), and at most 6 consecutive crashes. Usage: rt_watch.sh <log> <cmd...>
LOG=$1; shift; STALL=${STALL:-360}
A=${ATTEMPTS:-30}; [ $A -lt 30 ] && A=30
crashes=0
for attempt in $(seq 1 $A); do
  mark=$(wc -l < "$LOG" 2>/dev/null || echo 0)
  setsid "$@" >> "$LOG" 2>&1 &
  PG=$!
  age=0
  while kill -0 $PG 2>/dev/null; do
    sleep 60
    age=$(( $(date +%s) - $(stat -c %Y "$LOG") ))
    if [ $age -gt $STALL ]; then pkill -USR1 -f "wsp.robotwin_(hold|pairs)" -g $PG 2>/dev/null; sleep 5; echo "=== watchdog: stalled ${age}s, restart (attempt $attempt) $(date +%T)" >> "$LOG"; kill -- -$PG; sleep 20; kill -9 -- -$PG 2>/dev/null; break; fi
  done
  wait $PG 2>/dev/null; rc=$?
  [ $age -gt $STALL ] && { crashes=0; continue; }
  last=$(tail -n +$((mark + 1)) "$LOG" | grep -ao "=== client exit [0-9]*" | tail -1 | awk '{print $4}')
  [ "$last" = 0 ] && exit 0
  crashes=$((crashes + 1))
  if [ $crashes -ge 6 ]; then echo "=== watchdog: $crashes consecutive crashes (last rc=${last:-none}); giving up $(date +%T)" >> "$LOG"; exit 1; fi
  echo "=== watchdog: client crashed rc=${last:-none}, restart (attempt $attempt) $(date +%T)" >> "$LOG"
  kill -9 -- -$PG 2>/dev/null; sleep 30
done
