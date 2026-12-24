"""Convert a Triton model configuration from JSON to protobuf text format."""

import argparse
import sys
from pathlib import Path

from google.protobuf import json_format, text_format
from model_config_pb2 import ModelConfig


def convert_json_to_proto(json_path: Path, pbtxt_path: Path) -> None:
    """Parse a JSON model configuration and atomically write protobuf text."""
    if not json_path.is_file():
        raise FileNotFoundError(f"input configuration not found: {json_path}")

    # Do not leave an earlier result looking like a successful conversion.
    pbtxt_path.unlink(missing_ok=True)
    json_string = json_path.read_text(encoding="utf-8")

    model_config_message = ModelConfig()
    json_format.Parse(json_string, model_config_message)
    pbtxt_string = text_format.MessageToString(model_config_message)

    temporary_output = pbtxt_path.with_name(f".{pbtxt_path.name}.tmp")
    try:
        temporary_output.write_text(pbtxt_string, encoding="utf-8")
        temporary_output.replace(pbtxt_path)
    finally:
        temporary_output.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("json_file", nargs="?", type=Path, default=Path("config.json"))
    parser.add_argument("pbtxt_file", nargs="?", type=Path, default=Path("config.pbtxt"))
    args = parser.parse_args()

    try:
        convert_json_to_proto(args.json_file, args.pbtxt_file)
    except (OSError, UnicodeError, ValueError) as exc:
        print(f"Error converting {args.json_file} to protobuf text: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        # Protobuf raises ParseError (not consistently a ValueError across
        # supported versions); keep the failure visible to make(1) and callers.
        print(f"Error converting {args.json_file} to protobuf text: {exc}", file=sys.stderr)
        return 1

    print(f"Successfully converted {args.json_file} to {args.pbtxt_file}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
