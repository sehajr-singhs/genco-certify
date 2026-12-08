#!/usr/bin/env bash
# Package the code as a private Kaggle dataset and push the CPU kernel that runs the full
# fast-certificate evaluation. Usage: bash kaggle/push_kernel.sh [datset-message]
set -euo pipefail
cd "$(dirname "$0")/.."

mkdir -p kaggle/pkg
cp certify.py certificate.py pfdata.py evaluate_fastcert.py fetch.py kaggle/pkg/
cat > kaggle/pkg/dataset-metadata.json <<'EOF'
{
 "title": "genco-certify-code",
 "id": "sehajrsingh/genco-certify-code",
 "licenses": [{"name": "other"}]
}
EOF

# The Kaggle CLI builds its upload temp path from the relative -p path and does not create the
# parent directory on Windows, so make it first.
mkdir -p "${TEMP:-/c/Users/sehaj/AppData/Local/Temp}/.kaggle-uploads/kaggle/pkg" \
         "${TEMP:-/c/Users/sehaj/AppData/Local/Temp}/.kaggle-uploads/kaggle/kernel"

msg="${1:-fastcert code update}"
if kaggle datasets version -p kaggle/pkg -m "$msg" --dir-mode zip >/dev/null 2>&1; then
  echo "dataset versioned"
else
  kaggle datasets create -p kaggle/pkg --dir-mode zip
  echo "dataset created"
fi

kaggle kernels push -p kaggle/kernel
