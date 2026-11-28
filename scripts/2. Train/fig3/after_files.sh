#!/bin/bash
# fig3: run a command once every listed log contains its marker.   after_files.sh "<marker>=<file> ..." <command ...>
conds="$1"; shift
for c in $conds; do m="${c%%=*}"; f="${c#*=}"; until grep -qa "${m//_/ }" "$f" 2>/dev/null; do sleep 30; done; done
exec "$@"
