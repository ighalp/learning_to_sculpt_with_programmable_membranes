#!/bin/bash
# usage: guard.sh LIMIT_GB LOGFILE command...   runs the command and kills its process tree above LIMIT_GB total RSS
limit=$1; log=$2; shift 2
"$@" > "$log" 2>&1 &
pid=$!
peak=0
while kill -0 $pid 2>/dev/null; do
  kids=$(pgrep -P $pid | tr '\n' ',')
  rss=$(ps -o rss= -p ${kids}$pid 2>/dev/null | awk '{s+=$1} END {print s+0}')
  [ "$rss" -gt "$peak" ] && peak=$rss
  if [ "$rss" -gt $((limit*1048576)) ]; then
    echo "GUARD: killed at $((rss/1048576)) GB" >> "$log"; pkill -P $pid; kill $pid; break
  fi
  sleep 2
done
wait $pid 2>/dev/null
echo "GUARD: finished, peak total RSS $(awk -v p=$peak 'BEGIN{printf "%.1f", p/1048576}') GB" >> "$log"
