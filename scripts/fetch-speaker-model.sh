#!/bin/sh
# Downloads the speaker-detection weights that are bundled into the app (not committed: 66 MB).
# WeSpeaker CAM++ from Wespeaker/wespeaker-voxceleb-campplus-LM, Apache 2.0 (see Credits/ThirdPartyNotices.md).
# Run once after cloning; the Xcode build fails until the file is there.
set -eu
cd "$(dirname "$0")/.."
DEST="SagarTan/Speakers/Model/wespeaker-campplus.pt"
URL="https://huggingface.co/Wespeaker/wespeaker-voxceleb-campplus-LM/resolve/main/avg_model.pt"
SHA256="3ced11d16c68ee4d1b9b8aea2494f56516d7cc07782d451fb437480ad00a6ac7"

if [ -f "$DEST" ] && [ "$(shasum -a 256 "$DEST" | cut -d' ' -f1)" = "$SHA256" ]; then
    echo "$DEST is already up to date."
    exit 0
fi
mkdir -p "$(dirname "$DEST")"
curl -fL --retry 3 -o "$DEST.part" "$URL"
if [ "$(shasum -a 256 "$DEST.part" | cut -d' ' -f1)" != "$SHA256" ]; then
    rm -f "$DEST.part"
    echo "error: checksum mismatch for the downloaded speaker model" >&2
    exit 1
fi
mv "$DEST.part" "$DEST"
echo "Saved $DEST"
