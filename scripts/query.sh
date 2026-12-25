#!/usr/bin/env bash
# Example curl client for the safeline System One server (scripts/serve.sh).
#
# Usage:
#   bash scripts/query.sh                                      # defaults: localhost:20190, sample image, default model
#   bash scripts/query.sh --url http://127.0.0.1:20190         # specify server URL
#   bash scripts/query.sh http://127.0.0.1:20190               # URL may also be passed positionally
#   bash scripts/query.sh --url http://host:20190 --file /path/to/photo.jpg --model gemma-4-12b-jev
#   bash scripts/query.sh --url http://host:20190 --image /path/to/photo.jpg --transport base64
#
# Options:
#   --url URL             server base URL          (env: URL)
#   --file, --image FILE  image file to send       (env: IMAGE)
#   --model NAME          model name in request    (env: MODEL, default gemma-4-12b-jev)
#   --transport TYPE      multipart (default) or base64 (env: TRANSPORT)
#   -h, --help            show this help
#
# The server exposes POST /v1/systemone (noul / choice / score) and GET /health.
set -euo pipefail

URL=${URL:-http://127.0.0.1:20190}
IMAGE=${IMAGE:-/hub/datasets/image/ZJUICSR/Vision-Decision/images/00/0000001.jpg}
MODEL=${MODEL:-gemma-4-12b-jev}
TRANSPORT=${TRANSPORT:-multipart}
PYTHON=${PYTHON:-}

usage() {
    echo "Usage: $0 [--url URL] [--file IMAGE] [--model NAME] [--transport multipart|base64]" >&2
    echo "       $0 [URL] [IMAGE]" >&2
    echo "       $0 [URL]" >&2
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --url)
            [[ $# -ge 2 ]] || { echo "--url requires a value" >&2; usage; exit 2; }
            URL="$2"; shift 2 ;;
        --file|--image|-f)
            [[ $# -ge 2 ]] || { echo "$1 requires a value" >&2; usage; exit 2; }
            IMAGE="$2"; shift 2 ;;
        --model|-m)
            [[ $# -ge 2 ]] || { echo "--model requires a value" >&2; usage; exit 2; }
            MODEL="$2"; shift 2 ;;
        --transport)
            [[ $# -ge 2 ]] || { echo "--transport requires a value" >&2; usage; exit 2; }
            TRANSPORT="$2"; shift 2 ;;
        -h|--help)
            usage; exit 0 ;;
        http://*|https://*)
            URL="$1"; shift ;;
        *)
            if [[ -f "$1" ]]; then
                IMAGE="$1"; shift
            else
                echo "Unknown argument: $1" >&2; usage; exit 2
            fi ;;
    esac
done

# Normalise a trailing slash on the server base URL.
URL=${URL%/}

if [[ ! -f "$IMAGE" ]]; then
    echo "Image not found: $IMAGE" >&2
    exit 2
fi
if [[ -z "$PYTHON" ]]; then
    if [[ -x ".venv/bin/python" ]]; then
        PYTHON=.venv/bin/python
    else
        PYTHON=$(command -v python3 || true)
    fi
fi
if [[ -z "$PYTHON" ]]; then
    echo "python3 (or PYTHON=...) is required to build the request body" >&2
    exit 2
fi

TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

# Build the request JSON with the chosen model name and a placeholder-part asset.
MODEL="$MODEL" "$PYTHON" - "$TMP/request.json" <<'PY'
import json
import os

request = {
    "model": os.environ["MODEL"],
    "state": "photo",
    "assets": {"photo": {"type": "image", "part": "photo-file"}},
    "questions": {
        "has_animal": {"type": "noul", "instructions": "图中是否有动物？"},
        "main_object": {
            "type": "choice",
            "instructions": "图中最主要的是什么？",
            "criteria": {"狗": "", "猫": "", "鸟": "", "其他": ""},
        },
        "clarity": {
            "type": "score",
            "instructions": "请评估这张图片的清晰程度。",
            "criteria": ["完全模糊", "比较模糊", "中等", "比较清晰", "极其锐利"],
        },
    },
}
with open(os.sys.argv[1], "w") as fh:
    json.dump(request, fh, ensure_ascii=False)
PY

if [[ "$TRANSPORT" == "base64" ]]; then
    # Embed the image as canonical base64 in the JSON body.
    "$PYTHON" - "$TMP/request.json" "$IMAGE" "$TMP/request_b64.json" <<'PY'
import base64
import json
import sys

src, image_path, dst = sys.argv[1], sys.argv[2], sys.argv[3]
with open(src) as fh:
    request = json.load(fh)
for asset in request.get("assets", {}).values():
    asset.pop("part", None)
    with open(image_path, "rb") as fh:
        asset["data_base64"] = base64.b64encode(fh.read()).decode("ascii")
with open(dst, "w") as fh:
    json.dump(request, fh, ensure_ascii=False)
PY
    curl -sS "$URL/v1/systemone" \
        -H 'Content-Type: application/json' \
        --data-binary "@$TMP/request_b64.json"
elif [[ "$TRANSPORT" == "multipart" ]]; then
    # Upload the image as a multipart file part referenced by assets.photo.part.
    curl -sS "$URL/v1/systemone" \
        -F "request=@$TMP/request.json;type=application/json" \
        -F "photo-file=@$IMAGE;type=image/jpeg"
else
    echo "TRANSPORT must be 'multipart' or 'base64'" >&2
    exit 2
fi
echo
