#!/bin/bash
# Prints the crates.io checksum of qc-ring version $1, or nothing if that
# version is not published. Only a 404, or a non-empty index file whose
# lines all parse as JSON and none of which is that version, counts as not
# published. Anything else is retried, then fails.
set -euo pipefail
version=$1
index=$(mktemp)
trap 'rm -f "$index"' EXIT
for attempt in 1 2 3 4 5; do
    code=$(curl -sS --connect-timeout 10 --max-time 60 -o "$index" -w '%{http_code}' \
        https://index.crates.io/qc/-r/qc-ring) || code=error
    case $code in
        200)
            if [ -s "$index" ] && jq -s -e 'length > 0 and all(.[];
                    (.vers | type) == "string" and
                    (.cksum | type) == "string" and (.cksum | test("^[0-9a-f]{64}$")))' \
                    "$index" > /dev/null; then
                jq -r --arg v "$version" 'select(.vers == $v) | .cksum' "$index"
                exit 0
            fi
            code="200 with an empty or malformed index file"
            ;;
        404)
            exit 0
            ;;
    esac
    echo "crates.io index answered $code, attempt $attempt" >&2
    sleep 10
done
echo "crates.io index unreachable" >&2
exit 1
