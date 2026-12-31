#!/usr/bin/env python3
"""Repack an OmniRice GGUF with the 15 Silero VAD tensors from SenseVoice."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import gguf


VAD_PREFIX = "_model."


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path, help="OmniRice GGUF to copy")
    parser.add_argument("sensevoice", type=Path, help="SenseVoice GGUF containing Silero VAD weights")
    parser.add_argument("output", type=Path, help="new GGUF output path; must not exist")
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"Refusing to overwrite existing output: {args.output}")

    bundle = gguf.GGUFReader(args.bundle)
    sensevoice = gguf.GGUFReader(args.sensevoice)
    arch = bundle.fields["general.architecture"].contents()
    if arch != "gemma4-irodori":
        raise SystemExit(f"Unexpected bundle architecture: {arch}")

    present = {tensor.name for tensor in bundle.tensors}
    vad = [tensor for tensor in sensevoice.tensors if tensor.name.startswith(VAD_PREFIX)]
    if len(vad) != 15:
        raise SystemExit(f"Expected 15 VAD tensors, found {len(vad)}")
    names = {"sensevoice." + tensor.name for tensor in vad}
    duplicates = names & present
    if duplicates:
        raise SystemExit(f"Bundle already has VAD tensors: {sorted(duplicates)}")

    required = args.bundle.stat().st_size + sum(tensor.n_bytes for tensor in vad) + 512 * 1024**2
    free = os.statvfs(args.output.parent).f_bavail * os.statvfs(args.output.parent).f_frsize
    if free < required:
        raise SystemExit(f"Need about {required / 1024**3:.1f} GiB free; only {free / 1024**3:.1f} GiB available")

    writer = gguf.GGUFWriter(None, arch)
    writer.data_alignment = bundle.alignment
    for key, field in bundle.fields.items():
        # GGUFWriter creates these bookkeeping fields itself.
        if key.startswith("GGUF.") or key == "general.architecture":
            continue
        value_type = field.types[0]
        if value_type == gguf.GGUFValueType.ARRAY:
            writer.add_key_value(key, field.contents(), value_type, field.types[-1])
        else:
            writer.add_key_value(key, field.contents(), value_type)

    tensor_sets = [(bundle.tensors, ""), (vad, "sensevoice.")]
    for tensors, prefix in tensor_sets:
        for tensor in tensors:
            shape = tuple(reversed(tensor.shape.tolist()))
            writer.add_tensor(prefix + tensor.name, tensor.data, raw_shape=shape,
                              raw_dtype=tensor.tensor_type)

    partial = args.output.with_name(args.output.name + ".partial")
    if partial.exists():
        raise SystemExit(f"Refusing to overwrite existing partial output: {partial}")
    try:
        writer.write_header_to_file(partial)
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()
        check = gguf.GGUFReader(partial)
        added = sum(tensor.name.startswith("sensevoice._model.") for tensor in check.tensors)
        if added != 15 or len(check.tensors) != len(bundle.tensors) + 15:
            raise RuntimeError("Repacked GGUF failed tensor-count verification")
        os.replace(partial, args.output)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
    print(f"Wrote {args.output} ({args.output.stat().st_size} bytes, {added} VAD tensors)")


if __name__ == "__main__":
    main()
