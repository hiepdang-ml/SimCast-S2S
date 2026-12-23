#!/usr/bin/env bash
output=/scratch/zgp2ps/s2s_results/sanity_checks

while read -r lat lon; do
python -m scripts.reports.sanity1 --dataset era5 --sim-id reanalysis --variable tp --lat-index "$lat" --lon-index "$lon" --output "$output" "$@"

python -m scripts.reports.location --dataset era5 --lat-index "$lat" --lon-index "$lon" --output "$output" "$@"
done <<'POINTS'
120 15
71 17
42 180
183 264
89 24
149 229
53 285
88 111
149 213
166 199
142 166
80 27
132 253
33 79
189 283
3 217
19 75
26 32
20 8
143 278
58 135
153 201
63 216
158 34
47 248
188 114
113 22
66 249
161 193
140 239
47 34
42 114
85 211
73 280
49 112
96 78
191 115
153 267
25 261
34 287
19 58
POINTS
