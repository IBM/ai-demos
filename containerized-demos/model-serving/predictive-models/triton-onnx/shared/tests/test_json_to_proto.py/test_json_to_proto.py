"""Regression tests for the Triton JSON-to-protobuf conversion path."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

SHARED_DIR = Path(__file__).resolve().parents[1]
SHELL_SCRIPT = SHARED_DIR / "json_to_proto.sh"
PYTHON_SCRIPT = SHARED_DIR / "json_to_proto.py"


def load_converter_module():
    """Load the converter with lightweight protobuf modules for unit testing."""
    google = types.ModuleType("google")
    protobuf = types.ModuleType("google.protobuf")
    json_format = types.ModuleType("google.protobuf.json_format")
    text_format = types.ModuleType("google.protobuf.text_format")
    generated = types.ModuleType("model_config_pb2")

    class ModelConfig:
        def __init__(self):
            self.data = None

    def parse(value, message):
        message.data = json.loads(value)
        if not isinstance(message.data, dict):
            raise ValueError("model configuration must be a JSON object")

    json_format.Parse = parse
    text_format.MessageToString = lambda message: json.dumps(message.data, sort_keys=True)
    generated.ModelConfig = ModelConfig
    google.protobuf = protobuf
    protobuf.json_format = json_format
    protobuf.text_format = text_format

    with patch.dict(
        sys.modules,
        {
            "google": google,
            "google.protobuf": protobuf,
            "google.protobuf.json_format": json_format,
            "google.protobuf.text_format": text_format,
            "model_config_pb2": generated,
        },
    ):
        spec = importlib.util.spec_from_file_location("json_to_proto_under_test", PYTHON_SCRIPT)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    return module


class ConverterTests(unittest.TestCase):
    def setUp(self):
        self.converter = load_converter_module()
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / "config.json"
        self.output = self.root / "config.pbtxt"

    def test_valid_json_writes_protobuf_text(self):
        self.source.write_text('{"name": "demo"}', encoding="utf-8")

        self.converter.convert_json_to_proto(self.source, self.output)

        self.assertEqual(self.output.read_text(encoding="utf-8"), '{"name": "demo"}')
        self.assertFalse((self.root / ".config.pbtxt.tmp").exists())

    def test_missing_input_fails_without_creating_output(self):
        with self.assertRaises(FileNotFoundError):
            self.converter.convert_json_to_proto(self.source, self.output)

        self.assertFalse(self.output.exists())

    def test_malformed_json_removes_stale_output_and_fails(self):
        self.source.write_text('{not json', encoding="utf-8")
        self.output.write_text("old generated output", encoding="utf-8")

        with self.assertRaises(ValueError):
            self.converter.convert_json_to_proto(self.source, self.output)

        self.assertFalse(self.output.exists())
        self.assertFalse((self.root / ".config.pbtxt.tmp").exists())

    def test_non_object_json_fails_without_output(self):
        self.source.write_text('["not", "a", "model"]', encoding="utf-8")

        with self.assertRaises(ValueError):
            self.converter.convert_json_to_proto(self.source, self.output)

        self.assertFalse(self.output.exists())


class ShellScriptTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="protoc test ")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.bin = self.root / "bin"
        self.bin.mkdir()
        self.work = self.root / "working directory with spaces"
        self.work.mkdir()
        self.config = self.work / "config.json"
        self.config.write_text('{"name": "demo"}', encoding="utf-8")
        self._write_command(
            "curl",
            """#!/usr/bin/env bash
set -e
if [[ ${CURL_FAIL:-0} == 1 ]]; then exit 22; fi
while (($#)); do
    if [[ $1 == --output ]]; then shift; output=$1; fi
    shift
done
printf 'message ModelConfig {}\n' > "$output"
""",
        )
        self._write_command(
            "fake-python",
            """#!/usr/bin/env bash
set -e
if [[ $1 == -m && $2 == pip ]]; then
    [[ ${PIP_FAIL:-0} == 1 ]] && exit 7
    exit 0
fi
if [[ $1 == */json_to_proto.py ]]; then
    [[ ${CONVERTER_FAIL:-0} == 1 ]] && exit 8
    printf 'name: demo\n' > "$3"
    exit 0
fi
printf 'unexpected python arguments: %s\n' "$*" >&2
exit 9
""",
        )
        self.protoc = self.root / "protoc without execute bit"
        self.protoc.write_text(
            """#!/usr/bin/env bash
set -e
[[ ${PROTOC_FAIL:-0} == 1 ]] && exit 10
for arg in "$@"; do
    if [[ $arg == --python_out=* ]]; then output=${arg#--python_out=}; fi
done
printf '# generated\n' > "$output/model_config_pb2.py"
""",
            encoding="utf-8",
        )
        self.protoc.chmod(0o644)

    def _write_command(self, name: str, content: str):
        path = self.bin / name
        path.write_text(content, encoding="utf-8")
        path.chmod(0o755)

    def run_script(self, **extra_env):
        env = os.environ.copy()
        env.update(
            {
                "PATH": f"{self.bin}:{env['PATH']}",
                "PYTHON": str(self.bin / "fake-python"),
                "PROTOC": str(self.protoc),
            }
        )
        env.update({key: str(value) for key, value in extra_env.items()})
        return subprocess.run(
            ["bash", str(SHELL_SCRIPT)],
            cwd=self.work,
            env=env,
            text=True,
            capture_output=True,
            check=False,
        )

    def test_repairs_non_executable_protoc_and_handles_paths_with_spaces(self):
        result = self.run_script()

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(os.access(self.protoc, os.X_OK))
        self.assertEqual((self.work / "config.pbtxt").read_text(), "name: demo\n")
        self.assertIn("Successfully generated", result.stdout)

    def test_missing_config_fails_before_download(self):
        self.config.unlink()

        result = self.run_script()

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("config.json was not found", result.stderr)
        self.assertFalse((self.work / "model_config.proto").exists())

    def test_download_failure_stops_pipeline(self):
        result = self.run_script(CURL_FAIL=1)

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("could not download model_config.proto", result.stderr)
        self.assertFalse((self.work / "config.pbtxt").exists())

    def test_install_failure_stops_pipeline(self):
        result = self.run_script(PIP_FAIL=1)

        self.assertNotEqual(result.returncode, 0)
        self.assertFalse((self.work / "config.pbtxt").exists())
        self.assertNotIn("Successfully generated", result.stdout)

    def test_compiler_failure_stops_before_conversion(self):
        result = self.run_script(PROTOC_FAIL=1)

        self.assertNotEqual(result.returncode, 0)
        self.assertFalse((self.work / "config.pbtxt").exists())
        self.assertNotIn("Successfully generated", result.stdout)

    def test_conversion_failure_propagates(self):
        result = self.run_script(CONVERTER_FAIL=1)

        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn("Successfully generated", result.stdout)

    def test_unrepairable_compiler_permission_fails_clearly(self):
        self._write_command("chmod", "#!/usr/bin/env bash\nexit 1\n")

        result = self.run_script()

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("permission could not be repaired", result.stderr)


if __name__ == "__main__":
    unittest.main()

