#!/usr/bin/env bash
set -euo pipefail
mkdir -p "$(dirname "${BASH_SOURCE[0]}")/../assets"
cd "$(dirname "${BASH_SOURCE[0]}")/../assets"

checkout() {
    local url=$1 directory=$2 revision=$3
    shift 3
    if [[ ! -d "$directory/.git" ]]; then
        git init -q "$directory"
        git -C "$directory" remote add origin "$url"
        git -C "$directory" config remote.origin.promisor true
        git -C "$directory" config remote.origin.partialclonefilter blob:none
        if (($#)); then
            git -C "$directory" sparse-checkout init --cone
            git -C "$directory" sparse-checkout set "$@"
        fi
        git -C "$directory" fetch --depth 1 --filter=blob:none origin "$revision"
        git -C "$directory" checkout -q --detach FETCH_HEAD
    fi
    [[ "$(git -C "$directory" rev-parse HEAD)" == "$revision" ]]
    if (($#)); then
        git -C "$directory" sparse-checkout set "$@"
    fi
}

weight() {
    local url=$1 path=$2 digest=$3
    if [[ ! -f "$path" ]] || ! sha256sum --check --status <<< "$digest  $path"; then
        curl --fail --location --silent --show-error --retry 4 --retry-all-errors \
            --connect-timeout 15 --max-time 90 "$url" --output "$path.part"
        sha256sum --check <<< "$digest  $path.part"
        mv "$path.part" "$path"
    fi
}
checkout https://github.com/osrf/citysim.git citysim 3928b08e2598f5ead2e9b24640fe1bde262a136d
checkout https://github.com/osrf/gazebo_models.git gazebo_models 8163eb4b5e7e21985c6591d1c0bfb56468c0093f \
    prius_hybrid suv house_1 house_2 house_3 post_office asphalt_plane pine_tree oak_tree lamp_post construction_barrel hatchback hatchback_red
weight https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt yolov8n.pt \
    f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36
if [[ "${1:-}" == "--finalist" ]]; then
    weight https://github.com/CAIC-AD/YOLOPv2/releases/download/V0.0.1/yolopv2.pt yolopv2.pt \
        f2a8c8374203ae3e67ff9c184e931f763957de92a993b23269e4e721627f1f8c
fi
