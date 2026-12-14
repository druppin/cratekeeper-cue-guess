#!/usr/bin/env bash
# Copy Beat This output from another machine's gpu_frames.py run into this machine's cache, every minute
# until that run's Done line appears in its log. Only names the cache doesn't have yet; never overwrites.
#   tools/fetch_frames.sh user@host 'C:/Users/me/cue-guess-gpu/out' ~/.local/state/cratesync/cue-guess/beat-this-frames run.log
set -u
host=$1 remote=$2 cache=$3 log=$4
while :; do
  finished=$(grep -c "^Done:" "$log" 2>/dev/null)
  names=$(ssh -o BatchMode=yes "$host" "dir /b \"${remote//\//\\}\"" 2>/dev/null | tr -d '\r' | grep '\.npz$' | grep -v '\.tmp\.npz$')
  new=()
  for n in $names; do [ -e "$cache/$n" ] || new+=("$n"); done
  if [ ${#new[@]} -gt 0 ]; then
    tmp=$(mktemp -d "$cache/../fetch.XXXXXX")  # same filesystem as the cache: the mv below is a rename
    printf '%s\n' "${new[@]}" | xargs -n 100 | while read -r batch; do
      scp -q -o BatchMode=yes $(for n in $batch; do printf '%s:%s/%s ' "$host" "$remote" "$n"; done) "$tmp/" 2>/dev/null
    done
    for f in "$tmp"/*.npz; do [ -e "$f" ] && { [ -e "$cache/$(basename "$f")" ] || mv "$f" "$cache/"; }; done
    rm -rf "$tmp"
    echo "$(date +%H:%M) copied ${#new[@]}"
  fi
  [ "$finished" -gt 0 ] && { echo "remote run done"; break; }
  sleep 60
done
