#!/bin/bash
# Repoint checkpoint / Laplace symlinks in the eval folders to /data/s2/aziya_master/saved_logs/<run>/... when they
# point into opencood/logs/point_pillar_* (runs moved to saved_logs) or are broken but the run exists in saved_logs.
S=/data/s2/aziya_master/saved_logs
OLD=/data/s2/aziya_master/V2V4Real/opencood/logs
n=0
for root in $OLD/eval_final_v2v4real $OLD/eval_final_urbaning_v2x $OLD/eval_metrics5 $OLD/eval_async_v2v4real \
            /data/s3/aziya_master_workspace/urbaning_v2x/eval_metrics5; do
  [ -d $root ] || continue
  while IFS= read -r l; do
    t=$(readlink "$l")
    case "$t" in */point_pillar_*) ;; *) continue ;; esac
    rel=${t#*/point_pillar_}; new=$S/point_pillar_$rel
    [ "$t" = "$new" ] && continue
    if [ -e "$new" ] && { [[ "$t" == $OLD/point_pillar_* ]] || [ ! -e "$t" ]; }; then
      ln -sfn "$new" "$l"; n=$((n+1))
    fi
  done < <(find $root -type l)
done
echo "repointed $n links"
echo "still broken:"; find $OLD/eval_final_v2v4real $OLD/eval_final_urbaning_v2x $OLD/eval_metrics5 $OLD/eval_async_v2v4real /data/s3/aziya_master_workspace/urbaning_v2x/eval_metrics5 -xtype l 2>/dev/null
