#!/usr/bin/env bash

set -Eeuo pipefail

PYTHON_VERSION="${PYTHON_VERSION:-3.12}"
PYTHON="${PYTHON:-python${PYTHON_VERSION}}"
PROTOC_VERSION="${PROTOC_VERSION:-4.25.8}"
PROTO_URL="${PROTO_URL:-https://raw.githubusercontent.com/triton-inference-server/common/refs/heads/main/protobuf/model_config.proto}"
WORKING_DIR="$(pwd)"
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROTO_FILE="${WORKING_DIR}/model_config.proto"
CONFIG_FILE="${WORKING_DIR}/config.json"
OUTPUT_FILE="${WORKING_DIR}/config.pbtxt"

fail() {
    printf 'Error: %s\n' "$*" >&2
    exit 1
}

[[ -f "$CONFIG_FILE" ]] || fail "config.json was not found in ${WORKING_DIR}"

printf 'Downloading model_config.proto\n'
curl --fail --location --silent --show-error "$PROTO_URL" --output "$PROTO_FILE" \
    || fail "could not download model_config.proto from ${PROTO_URL}"

printf 'Installing protobuf dependencies with %s\n' "$PYTHON"
"$PYTHON" -m pip install protobuf
"$PYTHON" -m pip install --prefer-binary \
    --extra-index-url=https://wheels.developerfirst.ibm.com/ppc64le/linux \
    "libprotobuf==${PROTOC_VERSION}"

if [[ -z "${PROTOC:-}" ]]; then
    SITE_PACKAGES="$("$PYTHON" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')"
    PROTOC="${SITE_PACKAGES}/libprotobuf/bin/protoc"
fi

[[ -f "$PROTOC" ]] || fail "protoc was not found at ${PROTOC}; check the libprotobuf installation"

# Some libprotobuf wheels install protoc without its executable bit. Repair the
# user bit in the active Python environment before invoking that exact binary.
if [[ ! -x "$PROTOC" ]]; then
    chmod u+x "$PROTOC" || fail "${PROTOC} is not executable and its permission could not be repaired"
fi
[[ -x "$PROTOC" ]] || fail "${PROTOC} is not executable after repairing its permission"

PROTOC_LIB_DIR="$(dirname -- "$(dirname -- "$PROTOC")")/lib64"
export LD_LIBRARY_PATH="${PROTOC_LIB_DIR}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"

printf 'Generating Python protobuf definitions\n'
"$PROTOC" --python_out="$WORKING_DIR" "$PROTO_FILE"
[[ -f "${WORKING_DIR}/model_config_pb2.py" ]] \
    || fail "protoc completed without creating model_config_pb2.py"

printf 'Converting config.json to config.pbtxt\n'
PYTHONPATH="${WORKING_DIR}${PYTHONPATH:+:${PYTHONPATH}}" \
    "$PYTHON" "$SCRIPT_DIR/json_to_proto.py" "$CONFIG_FILE" "$OUTPUT_FILE"
[[ -s "$OUTPUT_FILE" ]] || fail "conversion completed without creating config.pbtxt"

printf 'Successfully generated %s\n' "$OUTPUT_FILE"
