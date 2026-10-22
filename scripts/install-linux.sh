#!/bin/sh
set -eu
source_dir=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
exec "$source_dir/bin/zhishu" install "$@"
