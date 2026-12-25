file(SHA256 "${ARTIFACT}" checksum)
file(WRITE "${ARTIFACT}.provenance.json"
  "{\n  \"commit\": \"${REVISION}\",\n  \"clean\": ${CLEAN},\n  \"diagnostic\": ${DIAGNOSTIC},\n  \"compiler\": \"${COMPILER}\",\n  \"sha256\": \"${checksum}\"\n}\n")
