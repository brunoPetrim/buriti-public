# Helpers of the manual validate-models workflow (D161), sourced by its steps: `. tools/ci-fetch.sh`. Needs REAL_DATA (the data folder).
# They are the same helpers as the heredoc of validate-real.yml (that workflow is not touched), plus `get_catalog_file`, which reads the
# URL, the SHA-256 and the size from the repository's own src/catalog.rs or tools/fixtures/models/formats.json through tools/ci-models.js.
# Nothing is executed from a download: every file is DATA, written to <output>.part, hashed, and moved into place only when the SHA-256
# is equal; a mismatch deletes it.
sha_of() {
  if command -v sha256sum >/dev/null 2>&1; then sha256sum "$1" | cut -d' ' -f1; else shasum -a 256 "$1" | cut -d' ' -f1; fi
}
# fetch_verified <https huggingface.co url> <expected sha256> <output file>
# On a failure FETCH_WHY holds the reason (the curl exit status, or the SHA-256 that was got), so the report says what happened.
FETCH_WHY=""
fetch_verified() {
  url="$1"; want="$2"; out="$3"; FETCH_WHY=""
  case "$url" in https://huggingface.co/*) ;; *) echo "refused: not a huggingface.co https url: $url"; return 1 ;; esac
  case "$want" in *[!0-9a-f]*|"") echo "refused: bad sha256 for $out"; return 1 ;; esac
  [ "${#want}" -eq 64 ] || { echo "refused: sha256 for $out is not 64 characters"; return 1; }
  curl --fail --silent --show-error --location --proto '=https' --proto-redir '=https' --tlsv1.2 \
    --retry 5 --retry-delay 15 --retry-all-errors --connect-timeout 30 --max-time 1500 -o "$out.part" "$url" < /dev/null
  rc=$?
  if [ "$rc" -ne 0 ]; then rm -f "$out.part"; FETCH_WHY="curl exit status $rc"; echo "download failed: $out ($FETCH_WHY)"; return 1; fi
  got="$(sha_of "$out.part")"
  if [ "$got" != "$want" ]; then
    rm -f "$out.part"
    FETCH_WHY="SHA-256 mismatch, got $got"
    echo "SHA-256 MISMATCH for $out: wanted $want, got $got. The file was deleted and is NOT used."
    return 1
  fi
  mv "$out.part" "$out"
  echo "verified $out ($want)"
}
# note_data <name> <verified|skipped|failed|info> <message>: one line of ci-out/data.tsv, read by tools/ci-report.js
note_data() {
  mkdir -p "$GITHUB_WORKSPACE/ci-out"
  printf '%s\t%s\t%s\n' "$1" "$2" "$3" >> "$GITHUB_WORKSPACE/ci-out/data.tsv"
}
free_gb() { df -Pk "$REAL_DATA" | awk 'NR == 2 { print int($4 / 1048576) }'; }
# need_disk <gb> <name>: returns 1 (and records the reason) when less than <gb> GB are free
need_disk() {
  have="$(free_gb)"
  if [ "$have" -lt "$1" ]; then
    echo "SKIPPED: $2 needs about $1 GB of free disk, only $have GB are free."
    note_data "$2" skipped "needs about $1 GB free disk, only $have GB free"
    return 1
  fi
}
# get_catalog_file <entry|format> <id or label> <output dir> : looks the file up with tools/ci-models.js (exit 3 = no valid hash: SKIP,
# nothing is invented), checks the disk (the size plus 2 GB) and downloads it with the SHA-256 check into <output dir>/<file name of the
# entry>. Returns 0 only when the file is verified on disk; then <dir>/last-file holds its path and <dir>/last-sha256 its hash. Returns 1
# for a skip or a failure (the reason is already in ci-out/data.tsv).
get_catalog_file() {
  kind="$1"; key="$2"; dir="$3"
  rm -rf "$dir"; mkdir -p "$dir"
  line="$(node tools/ci-models.js "$kind" "$key")" || { note_data "$key" skipped "no usable entry in the repository tables (no hash, so nothing is downloaded)"; return 1; }
  url="$(printf '%s' "$line" | cut -f1)"; sha="$(printf '%s' "$line" | cut -f2)"; file="$(printf '%s' "$line" | cut -f3)"; size="$(printf '%s' "$line" | cut -f4)"
  need=$(( size / 1000000000 + 2 ))
  need_disk "$need" "$key (model file)" || return 1
  fetch_verified "$url" "$sha" "$dir/$file" || { note_data "$key" failed "download or SHA-256 check failed (${FETCH_WHY:-no reason recorded})"; rm -f "$dir/$file"; return 1; }
  note_data "$key" verified "SHA-256 checked, $size bytes, $url"
  printf '%s' "$dir/$file" > "$dir/last-file"
  printf '%s' "$sha" > "$dir/last-sha256"
}
# get_manifest_folder <name> <dest dir> <repo> <manifest>: revision and hashes of the 5 fixed files from the manifest; SKIPS (return 1,
# with a note) when the manifest is missing or incomplete. Creates <dest>.ok when all five files are verified.
get_manifest_folder() {
  name="$1"; dest="$2"; repo="$3"; m="$4"
  rm -f "$dest.ok"
  if [ ! -f "$m" ]; then echo "SKIPPED: $m does not exist."; note_data "$name" skipped "no $m"; return 1; fi
  rev="$(awk '$1 == "revision" && length($2) == 40 && $2 !~ /[^0-9a-f]/ { print $2; exit }' "$m")"
  if [ -z "$rev" ]; then echo "SKIPPED: $m has no valid 'revision <40 hex>' line."; note_data "$name" skipped "$m has no valid revision line"; return 1; fi
  mkdir -p "$dest"
  for f in config.json model.safetensors model.safetensors.index.json tokenizer.json tokenizer_config.json; do
    sha="$(awk -v n="$f" '$2 == n && length($1) == 64 && $1 !~ /[^0-9a-f]/ { print $1; exit }' "$m")"
    if [ -z "$sha" ]; then echo "SKIPPED: $m has no SHA-256 line for $f."; note_data "$name" skipped "$m has no SHA-256 for $f"; return 1; fi
    fetch_verified "https://huggingface.co/$repo/resolve/$rev/$f" "$sha" "$dest/$f" || { note_data "$name" failed "download or SHA-256 check of $f failed"; return 1; }
  done
  touch "$dest.ok"
  note_data "$name" verified "$repo at $rev, hashes from $m"
}
