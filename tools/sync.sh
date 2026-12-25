#!/usr/bin/env bash
# The three servers exchange files through origin/main with nobody in between (coord/PROTOCOL.md).
#   bash tools/sync.sh test                          does GitHub accept this server's deploy key? (pushes nothing)
#   bash tools/sync.sh pull                          fetch, then fast-forward or rebase onto origin/main
#   bash tools/sync.sh push "<message>" <path>...    commit exactly these paths if they changed, rebase, push (5 tries)
#   bash tools/sync.sh push                          push commits that already exist (e.g. made by a pack phase)
# Fetch uses the remote `origin` as it is (the repository is readable without a key). Push goes over SSH with the
# deploy key of this server:
#   key    git config bx.key <path>          default ~/.ssh_bx/id_ed25519   (make one: see coord/PROTOCOL.md)
#   port   git config bx.port 443            only where port 22 is closed (ssh.github.com:443)
# GitHub's published ed25519 host key is pinned next to the key (<key dir>/known_hosts); no other host key is accepted.
# Never forces. Never adds a path that was not given. A file has one writer (coord/PROTOCOL.md), so a rebase does not
# conflict; if it does, the script stops and changes nothing on the remote.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
PHASE=${1:?test | pull | push}; shift
say() { echo "[$(date -u -d '+9 hours' '+%F %T') KST] sync: $*"; }
die() { say "FAILED: $*" >&2; exit 1; }
KEY=$(git config --get bx.key || true); KEY=${KEY:-$HOME/.ssh_bx/id_ed25519}
KH=$(dirname "$KEY")/known_hosts
HOSTKEY='ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIOMqqnkVzrm0SdG6UOoqKLsabgH5C9okWi0dh2l9GKJl'   # SHA256:+DiY3wvvV6TuJJhbpZisF/zLDA0zPMSvHdkr4UvCOqU
REPO_PATH=$(git remote get-url origin | sed -E 's#^(https://github\.com/|git@github\.com:|ssh://git@(ssh\.)?github\.com(:[0-9]+)?/)##; s#\.git$##')
[[ "$REPO_PATH" =~ ^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$ ]] || die "cannot read owner/repository from the remote origin ($REPO_PATH)"
if [ "$(git config --get bx.port || true)" = 443 ]; then HOST=ssh.github.com; URL=ssh://git@ssh.github.com:443/$REPO_PATH.git; PORT="-p 443"
else HOST=github.com; URL=git@github.com:$REPO_PATH.git; PORT=""; fi
SSH="ssh -i $KEY -o IdentitiesOnly=yes -o UserKnownHostsFile=$KH -o StrictHostKeyChecking=yes -o BatchMode=yes -o ConnectTimeout=20"
need_key() {
  [ -f "$KEY" ] || die "no deploy key at $KEY (coord/PROTOCOL.md, section 2)"
  [ -f "$KH" ] || printf 'github.com %s\n[ssh.github.com]:443 %s\n' "$HOSTKEY" "$HOSTKEY" > "$KH"
}
onto_main() {   # bring HEAD onto origin/main; local commits are kept on top
  git fetch -q origin main || return 1
  git merge-base --is-ancestor origin/main HEAD && return 0                       # already contains it
  if git merge-base --is-ancestor HEAD origin/main; then git merge -q --ff-only origin/main; return $?; fi
  git rebase -q --autostash origin/main && return 0
  git rebase --abort 2> /dev/null
  die "rebase onto origin/main stopped on a conflict; nothing was pushed. Do not resolve it by overwriting: write it in your status file"
}

case "$PHASE" in
test)
  need_key
  out=$($SSH $PORT -T git@$HOST 2>&1) || true
  case "$out" in
    *"Hi $REPO_PATH!"*"successfully authenticated"*) say "ok: GitHub accepts the key of this server for $REPO_PATH (write access shows at the first push)" ;;
    *"successfully authenticated"*) die "the key is accepted, but not as a deploy key of $REPO_PATH: $out" ;;
    *) say "public key to register (repository Settings -> Deploy keys -> Add deploy key, Allow write access):"; cat "$KEY.pub"
       die "GitHub does not accept this key yet: $out" ;;
  esac ;;
pull)
  onto_main || die "fetch or fast-forward failed (local changes in the way?)"
  say "at $(git rev-parse --short HEAD) (origin/main $(git rev-parse --short origin/main))" ;;
push)
  need_key
  if [ $# -ge 1 ]; then
    msg=$1; shift; [ $# -ge 1 ] || die "push \"<message>\" needs the paths to commit"
    git add -- "$@" || die "git add"
    if ! git diff --cached --quiet -- "$@"; then git commit -q -m "$msg" -- "$@" || die "git commit"; fi
  fi
  for try in 1 2 3 4 5; do
    onto_main || { say "fetch failed (try $try)"; sleep $((5 + RANDOM % 20)); continue; }
    [ "$(git rev-parse HEAD)" = "$(git rev-parse origin/main)" ] && { say "nothing to push ($(git rev-parse --short HEAD))"; exit 0; }
    if GIT_SSH_COMMAND="$SSH" git push -q "$URL" HEAD:main; then
      git fetch -q origin main; say "pushed $(git rev-parse --short HEAD)"; exit 0
    fi
    say "push refused (try $try); fetching again"; sleep $((5 + RANDOM % 20))
  done
  die "push failed 5 times; the commits stay local and go out with the next push" ;;
*) echo "unknown phase $PHASE" >&2; exit 2 ;;
esac
