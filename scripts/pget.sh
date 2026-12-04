#!/bin/bash
# pget.sh URL OUT SIZE PARTS — parallel ranged download with per-part resume
set -u
URL=$1 OUT=$2 SIZE=$3 N=$4; D=$OUT.parts; mkdir -p "$D"
CH=$(( (SIZE + N - 1) / N ))
for i in $(seq 0 $((N-1))); do
  s=$((i*CH)); e=$((s+CH-1)); [ $e -ge $SIZE ] && e=$((SIZE-1)); want=$((e-s+1))
  ( for try in $(seq 1 30); do
      have=$(stat -c %s "$D/$i" 2>/dev/null || echo 0)
      [ "$have" -ge "$want" ] && break
      curl -sL --speed-limit 1000000 --speed-time 20 -r $((s+have))-$e "$URL" >> "$D/$i"
    done ) &
done
wait
for i in $(seq 0 $((N-1))); do cat "$D/$i"; done > "$OUT.tmp"
if [ "$(stat -c %s "$OUT.tmp")" = "$SIZE" ]; then mv "$OUT.tmp" "$OUT" && rm -rf "$D" && echo "DONE $OUT"; else echo "SIZE_MISMATCH $OUT"; fi
