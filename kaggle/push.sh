#!/bin/bash
# Uploads the training notebook to Kaggle and starts it on two T4 GPUs.
#   bash kaggle/push.sh          the full training
#   bash kaggle/push.sh test     a 10-minute hardware test
set -euo pipefail
cd "$(dirname "$0")"
command -v kaggle > /dev/null || { echo "Install the Kaggle command first: pip install kaggle"; exit 1; }
owner=${KAGGLE_USERNAME:-$(kaggle config view | sed -n 's/.*username: *//p')}
[ -n "$owner" ] && [ "$owner" != None ] || { echo "Sign in to Kaggle first, or set KAGGLE_USERNAME."; exit 1; }
folder=$(mktemp -d)
trap 'rm -rf "$folder"' EXIT
MODE="${1:-train}" OWNER="$owner" python3 - "$folder" <<'PY'
import json, os, sys
folder, mode = sys.argv[1], os.environ["MODE"]
notebook = open("../notebooks/caption_train.ipynb").read()
assert mode in ("train", "test") and 'MODE = \\"train\\"' in notebook
open(f"{folder}/caption_train.ipynb", "w").write(notebook.replace('MODE = \\"train\\"', f'MODE = \\"{mode}\\"', 1))
meta = json.load(open("kernel-metadata.json"))
json.dump({**meta, "id": os.environ["OWNER"] + "/caption-train", "code_file": "caption_train.ipynb"}, open(f"{folder}/kernel-metadata.json", "w"))
PY
kaggle kernels push -p "$folder"
echo "Progress: https://www.kaggle.com/code/$owner/caption-train"
