#!/bin/sh
# SPDX-License-Identifier: EUPL-1.2
set -eu
msg_file="${1:?commit message file required}"
if [ ! -f "$msg_file" ] || [ ! -r "$msg_file" ]; then
  echo "commit-msg: cannot read $msg_file" >&2
  exit 1
fi
if git rev-parse -q --verify MERGE_HEAD >/dev/null 2>&1; then
  exit 0
fi
ident=$(git var GIT_COMMITTER_IDENT | sed -n 's/^\(.*>\) [0-9][0-9]* [-+][0-9][0-9]*$/Signed-off-by: \1/p')
if [ -z "$ident" ]; then
  echo "commit-msg: cannot determine committer identity" >&2
  exit 1
fi
if ! git interpret-trailers --parse < "$msg_file" | grep -qxF -e "$ident"; then
  echo "commit-msg: missing $ident" >&2
  echo "hint: use git commit --signoff or git merge --signoff" >&2
  exit 1
fi
