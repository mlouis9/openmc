# usage: bash job.sh NAME DIR MINLINES cmd...  (skip if DIR/NAME.json exists or DIR/NAME.rows.jsonl has >= MINLINES rows; restart-safe queues)
name=$1; dir=$(readlink -f $2); minl=$3; shift 3
[ -f $dir/$name.json ] && exit 0
if [ -f $dir/$name.rows.jsonl ]; then
  nl=$(wc -l < $dir/$name.rows.jsonl); [ $nl -ge $minl ] && exit 0
  rm -f $dir/$name.rows.jsonl $dir/$name.qoi.json
fi
export RMC_ROWS_JSONL=$dir/$name.rows.jsonl RMC_QOI_SNAP=$dir/$name.qoi.json
"$@"
