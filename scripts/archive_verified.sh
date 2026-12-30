#!/bin/bash
# Shared by the two prepost jobs. Both callers use set -euo pipefail.
: "${SLURM_JOB_ID:?Use sbatch}"
[[ $SRC = /* && $DST = /* && -d $SRC ]] || { echo "Invalid archive roots" >&2; exit 1; }
mkdir -p "$DST"
[[ ! "$SRC" -ef "$DST" ]] || exit 1
export LC_ALL=C
unset TAR_OPTIONS
CHECK=$(mktemp -d /tmp/forecast-check.XXXXXXXX)
trap 'rm -f -- "$CHECK/source" "$CHECK/archive"; rmdir "$CHECK"' EXIT

verify_archive() {
    # tar --compare checks stored entries. Compare both lists as well, since
    # a previous archive may lack files added to WORK after it was written.
    tar --compare --verbose --quoting-style=literal -f "$1" -C "$SRC" |
        sed 's:/$::' | sort > "$CHECK/archive"
    (
        cd "$SRC"
        # Require a self-contained tree of ordinary files and directories.
        bad=$(find "$NAME" \( ! -type f ! -type d -o -name $'*\n*' \) -print -quit)
        if [[ -n $bad ]]; then
            echo "Unsafe filename, symlink or special file under $NAME" >&2
            exit 1
        fi
        find "$NAME" -print | sort > "$CHECK/source"
    )
    cmp "$CHECK/source" "$CHECK/archive"
}


archive_verified() {
    local NAME=$1 ARCHIVE="$DST/$1.tar" TMP
    [[ $NAME =~ ^[[:alnum:]][[:alnum:]_.-]*$ && ! -L "$SRC/$NAME" ]] || return 1
    case "$(realpath "$DST")/" in
        "$(realpath "$SRC/$NAME")/"*) echo "Archive inside source" >&2; return 1 ;;
    esac
    if [[ -e "$ARCHIVE" || -L "$ARCHIVE" ]]; then
        ARCHIVE="$DST/${NAME}_$(date +%Y%m%d)_${SLURM_JOB_ID}.tar"
    fi
    TMP="$ARCHIVE.partial.$SLURM_JOB_ID"
    if [[ -e "$ARCHIVE" || -L "$ARCHIVE" || -e "$TMP" || -L "$TMP" ]]; then
        echo "Archive destination already used: $ARCHIVE" >&2
        return 1
    fi
    echo "Creating $TMP"
    tar -cf "$TMP" -C "$SRC" "$NAME"
    echo "Verifying $TMP"
    verify_archive "$TMP"
    mv -nT "$TMP" "$ARCHIVE"
    [[ ! -e "$TMP" && -s "$ARCHIVE" ]] || return 1
    echo "Verified $ARCHIVE"
}
