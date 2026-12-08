#!/usr/bin/env bash
# Print the two method diagrams to paper/figures/ as PDF with headless Chrome,
# the tool the committed PDFs were made with. Run from the repository root.
set -eu
CHROME="${CHROME:-/Applications/Google Chrome.app/Contents/MacOS/Google Chrome}"
TMP=$(mktemp -d)
for name in method_fair_gem method_fair_derpp; do
  svg="$PWD/paper/assets/$name.svg"
  printf '<html><head><style>@page{size:520px 610px;margin:0}html,body{margin:0}img{display:block;width:520px;height:610px}</style></head><body><img src="file://%s"></body></html>' "$svg" > "$TMP/$name.html"
  "$CHROME" --headless=new --disable-gpu --no-pdf-header-footer --print-to-pdf="$PWD/paper/figures/$name.pdf" "file://$TMP/$name.html" 2>/dev/null
  echo "wrote paper/figures/$name.pdf"
done
rm -rf "$TMP"
