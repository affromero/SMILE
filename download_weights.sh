#!/usr/bin/env bash
set -eu
cd -- "$(dirname -- "$0")"

# The original download is offline. Never overwrite a user's archive.
models=models/pretrained_models
missing=0
for file in \
    "$models"/smileSEM_{G,F,S}_ema.pth \
    "$models/wing.ckpt" \
    "$models/smileSYN_256.pth" \
    "$models/attribute_rgb_male_female_eyeglasses_hair_bangs_earrings_hat.pth" \
    metrics/segmentation_weights.pth
do
    if [[ ! -f "$file" || ! -r "$file" || ! -s "$file" ]]; then
        printf 'Missing or unreadable: %s\n' "$file" >&2
        missing=1
    fi
done

if (( missing )); then
    echo 'The original download is offline. See README.md for the demo files.' >&2
    exit 1
fi
echo 'All seven local demo files are present. Their contents are unverified.'
