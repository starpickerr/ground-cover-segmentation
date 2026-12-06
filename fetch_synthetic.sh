#!/bin/sh
set -eu

fetch() {
    checksum=$1
    filename=$2
    if [ -f "$filename" ]; then
        printf '%s  %s\n' "$checksum" "$filename" | sha256sum -c --status &&
            { echo "Verified cached $filename"; return; }
        echo "Existing file does not match SHA-256: $filename" >&2
        return 1
    fi
    part=$filename.part
    # A complete partial file may remain if the previous run stopped before rename.
    if ! printf '%s  %s\n' "$checksum" "$part" | sha256sum -c --status 2>/dev/null; then
        attempt=1
        until curl -fsSL --http1.1 --connect-timeout 20 \
            --speed-limit 8192 --speed-time 60 --limit-rate 16M -C - \
            "$3/$filename?download=true" -o "$part"; do
            if printf '%s  %s\n' "$checksum" "$part" | sha256sum -c --status 2>/dev/null; then
                break
            fi
            if [ "$attempt" -ge 5 ]; then
                echo "Transfer failed after $attempt attempts: $filename" >&2
                return 1
            fi
            attempt=$((attempt + 1))
            sleep 2
        done
        printf '%s  %s\n' "$checksum" "$part" | sha256sum -c --status ||
            { echo "SHA-256 mismatch: $part" >&2; return 1; }
    fi
    mv "$part" "$filename"
    echo "Downloaded and verified $filename"
}

if [ "${1:-}" = --fetch ]; then
    fetch "$2" "$3" "$4"
    exit
fi

script=$(realpath "$0")
root=${1:-/nfs_share/xiongyiran/ground-cover-segmentation/data/synthetic}
jobs=${DOWNLOAD_JOBS:-4}
base=https://huggingface.co/datasets/emiliiia/SyntheWorld-Ground-Cover-4Class/resolve/809a459b5cdff5b73586d15b93bd26682a7d71eb
mkdir -p "$root/data"
cd "$root"
exec 9>.download.lock
flock -n 9 || { echo 'A download is already running for this dataset directory.' >&2; exit 1; }

sums_hash=25388177033adc02aad72106b73088d4e4f7172724ca63ac41e543561c6953ee
if [ ! -f SHA256SUMS ]; then
    curl -fsSL --retry 4 --connect-timeout 20 "$base/SHA256SUMS" -o SHA256SUMS.part
    printf '%s  %s\n' "$sums_hash" SHA256SUMS.part | sha256sum -c --status
    mv SHA256SUMS.part SHA256SUMS
fi
printf '%s  %s\n' "$sums_hash" SHA256SUMS | sha256sum -c --status
awk '$2 !~ /^data\// {print}
     $2 ~ /^data\// {lines[$2]=$0}
     END {
         for (i=0; i<24; i++) {
             if (i<6) print lines[sprintf("data/validation-%05d-of-00006.zip", i)]
             print lines[sprintf("data/train-%05d-of-00024.zip", i)]
         }
     }' SHA256SUMS | xargs -n 2 -P "$jobs" sh -c '
    sh "$1" --fetch "$3" "$4" "$2"
' sh "$script" "$base"
