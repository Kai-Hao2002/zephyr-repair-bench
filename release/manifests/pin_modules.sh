#!/bin/bash
# 把 Dockerfile 新建的 sandbox 映像裡的 Zephyr 模組對齊到論文映像的版本 (在容器內、有網路時執行)。
# Pin the modules of a freshly built sandbox image to the revisions recorded from a thesis image.
# Run inside a container of the new image, with network access; see release/manifests/README.md.
# Not part of the thesis pipeline and not tested end to end; a pinned rebuild is still not bit-identical.
set -euo pipefail
LIST="$1"
cd /zephyrproject
while read -r name path sha url; do
    [ "$sha" = "N/A" ] && continue
    if [ ! -d "$path/.git" ]; then
        git init -q "$path" && git -C "$path" remote add origin "$url"
    fi
    git -C "$path" fetch -q --depth 1 origin "$sha"
    git -C "$path" -c advice.detachedHead=false checkout -q "$sha"
    echo "pinned $name $sha"
done < "$LIST"
