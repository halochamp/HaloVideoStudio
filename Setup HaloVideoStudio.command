#!/bin/bash
# Double-click in Finder: installs HaloVideoStudio (Python packages, and on request the ~47 GB MiniMax-H3 weights).
cd "$(dirname "$0")" || exit 1
./install.sh
echo
read -r -p "Press Return to close this window." _
