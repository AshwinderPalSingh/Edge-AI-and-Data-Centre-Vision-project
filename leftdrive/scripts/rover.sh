#!/usr/bin/env bash
set -euo pipefail
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec "$script_dir/run.sh" scenario:=city_rover start:=depot destination:=manual \
  "output:=runs/rover-$(date +%Y%m%d-%H%M%S)" gui:=true rviz:=true batch:=false record:=false timeout:=3600. "$@"
