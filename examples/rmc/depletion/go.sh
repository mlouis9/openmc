# relaunch the lanes after a restart (idempotent)
cd /home/claude/vwork/dep
pgrep -f lane_analog.sh > /dev/null || setsid nohup bash lane_analog.sh water g126 fast gd >> lane_analog.out 2>&1 < /dev/null &
pgrep -f lane_rmc.sh > /dev/null || setsid nohup bash lane_rmc.sh g126:40 water:40 fast:100 gd:40 >> lane_rmc.out 2>&1 < /dev/null &
pgrep -f lane_analog2.sh > /dev/null || setsid nohup bash lane_analog2.sh >> lane_analog2.out 2>&1 < /dev/null &
