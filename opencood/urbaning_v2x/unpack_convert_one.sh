#!/bin/bash
# Unpack and convert one UrbanIng-V2X sequence. Usage: unpack_convert_one.sh <sequence>
# Skips steps already done, so it can be re-run safely.
# Set URBANING_ROOT (data folder with raw/dataset/<sequence>.7z.*) and URBANING_PY (python of the env
# with the official urbaning devkit) to your own paths; the defaults are the thesis paths.
set -e
S=$1
ROOT=${URBANING_ROOT:-/data/s3/aziya_master_workspace/urbaning_v2x}
D=$ROOT/raw/dataset
LOG=$ROOT/logs_convert/$S.log
PY=${URBANING_PY:-/home/sysgen/.conda/envs/urbaning/bin/python}
HERE=$(cd "$(dirname "$0")" && pwd)
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
mkdir -p $ROOT/logs_convert
{
if [ ! -f $D/$S/.unpacked ]; then
  echo "unpacking $S"
  rm -rf $D/$S $D/tmp_$S
  7z x -y -bd $D/$S.7z.001 -o$D/tmp_$S > /dev/null
  if [ -d $D/tmp_$S/$S ] && [ $(ls $D/tmp_$S | wc -l) -eq 1 ]; then
    mv $D/tmp_$S/$S $D/$S; rmdir $D/tmp_$S
  else
    mv $D/tmp_$S $D/$S
  fi
  touch $D/$S/.unpacked
  echo "UNPACK DONE"
fi
if [ -f $ROOT/logs_convert/$S.done ]; then echo "already converted"; exit 0; fi
$PY -E $HERE/convert_lidar_only.py $ROOT/raw $ROOT/opencood/all $S 2>&1 | tr '\r' '\n' | grep -v "/it\]$" | grep -v "it/s\]$"
if tail -3 $LOG | grep -q "CONVERT DONE"; then touch $ROOT/logs_convert/$S.done; else echo "CONVERT FAILED"; exit 1; fi
} >> $LOG 2>&1
