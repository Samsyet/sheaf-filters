#!/bin/sh
# Downloads the PhysioNet data used by the real-data examples (about 110 MB).
#
#   MIT-BIH Arrhythmia Database (Moody & Mark 2001; Goldberger et al. 2000)
#   MIT-BIH Noise Stress Test Database (Moody, Muldrow & Mark 1984)
#
# Both are published by PhysioNet under the Open Data Commons Attribution
# License v1.0. See data/README.md for citations.
set -eu
cd "$(dirname "$0")"
get() { # dir url
    f="$1/$(basename "$2")"
    [ -s "$f" ] && return 0
    # download to a temporary name so an interrupted run never leaves a
    # truncated file that looks complete
    curl -fsSL --retry 5 --retry-delay 5 -o "$f.part" "$2" && mv "$f.part" "$f"
}
mkdir -p mitdb nstdb
for r in 100 101 102 103 104 105 106 107 108 109 111 112 113 114 115 116 117 118 119 \
         121 122 123 124 200 201 202 203 205 207 208 209 210 212 213 214 215 217 219 \
         220 221 222 223 228 230 231 232 233 234; do
    for ext in hea dat atr; do get mitdb "https://physionet.org/files/mitdb/1.0.0/$r.$ext"; done
done
for r in bw ma em; do
    for ext in hea dat; do get nstdb "https://physionet.org/files/nstdb/1.0.0/$r.$ext"; done
done
echo "data ready: $(du -sh mitdb nstdb | tr '\n' ' ')"
