#!/usr/bin/env bash
# Download a spread sample of Fineweb-Edu-Chinese-V2.1 (score 4-5) parquet files.
set -u
OUT="D:/claude_shujv/小模型形状量化/data/raw_v21"
BASE="https://hf-mirror.com/datasets/opencsg/Fineweb-Edu-Chinese-V2.1/resolve/main/4_5"

fetch() {
  f=$(printf "%06d" "$1")
  if [ -s "$OUT/$f.parquet" ]; then
    return 0
  fi
  for try in 1 2 3; do
    if curl -fsL --max-time 300 "$BASE/$f.parquet" -o "$OUT/$f.part"; then
      mv "$OUT/$f.part" "$OUT/$f.parquet"
      return 0
    fi
    sleep 2
  done
  echo "FAIL $f" >> "$OUT/failed.txt"
}

export -f fetch
export OUT BASE
# every other file across the first 1000: 0,2,4,...,998
seq 0 2 998 | xargs -P 8 -I{} bash -c 'fetch {}'

echo "DONE files=$(ls "$OUT"/*.parquet 2>/dev/null | wc -l) size=$(du -sh "$OUT" | cut -f1)"
