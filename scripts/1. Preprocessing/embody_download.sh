#!/bin/bash
# fig3: download the Embody 3D archives listed in urls.tsv (name <TAB> signed link) into this folder, three at a time,
# resumable.  The links are read from per-file curl config files (mode 600) so they never appear on a command line.
#   embody_dl.sh head   -> sizes only        embody_dl.sh get -> download        log: download.log
cd "$(dirname "$0")" || exit 1
umask 077
mode="${1:-head}"
while IFS=$'\t' read -r name url; do
  [ -z "$name" ] && continue
  printf 'url = "%s"\n' "$url" > ".cfg_$name"
  if [ "$mode" = head ]; then
    echo "$name $(curl -sS -I -L -K ".cfg_$name" | tr -d '\r' | awk 'tolower($1)=="http/2"||tolower($1)=="http/1.1"{c=$2} tolower($1)=="content-length:"{l=$2} END{printf "http %s bytes %s", c, l}')"
  else
    ( curl -sS -L --fail --retry 10 --retry-delay 15 -C - -o "$name" -K ".cfg_$name"; echo "$(date -u +%FT%TZ) $name exit $? size $(stat -c %s "$name" 2>/dev/null)" >> download.log ) &
    while [ "$(jobs -rp | wc -l)" -ge 3 ]; do sleep 5; done
  fi
done < urls.tsv
wait
[ "$mode" = get ] && echo "EMBODY DOWNLOAD DONE" >> download.log
