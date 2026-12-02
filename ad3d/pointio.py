from __future__ import annotations

import struct
from pathlib import Path

import numpy as np

from .contracts import observation_xyz


POINT_SUFFIXES = {".pcd", ".ply", ".obj", ".npy", ".npz"}
PLY_TYPES = {
    "char": "i1", "int8": "i1", "uchar": "u1", "uint8": "u1",
    "short": "i2", "int16": "i2", "ushort": "u2", "uint16": "u2",
    "int": "i4", "int32": "i4", "uint": "u4", "uint32": "u4",
    "float": "f4", "float32": "f4", "double": "f8", "float64": "f8",
}


def _read_bytes(stream, size):
    data = stream.read(size)
    if len(data) != size:
        raise ValueError("Truncated binary point cloud")
    return data


def _lzf_decompress(data: bytes, capacity: int) -> bytearray:
    """Decode PCD's LZF blocks, including overlapping back references."""
    output = bytearray(capacity)
    cursor = written = 0
    while cursor < len(data):
        control = data[cursor]
        cursor += 1
        if control < 32:
            count = control + 1
            if cursor + count > len(data) or written + count > capacity:
                raise ValueError("Invalid LZF literal block")
            output[written:written + count] = data[cursor:cursor + count]
            cursor += count
        else:
            count = control >> 5
            if count == 7:
                if cursor >= len(data):
                    raise ValueError("Truncated LZF length")
                count += data[cursor]
                cursor += 1
            if cursor >= len(data):
                raise ValueError("Truncated LZF offset")
            offset = ((control & 31) << 8) + data[cursor] + 1
            cursor += 1
            count += 2
            if offset > written or written + count > capacity:
                raise ValueError("Invalid LZF back reference")
            block = output[written - offset:written - offset + min(offset, count)]
            output[written:written + count] = (block * ((count + len(block) - 1) // len(block)))[:count]
        written += count
    if written != capacity:
        raise ValueError("Wrong decompressed PCD payload size")
    return output


def _read_pcd(path: Path) -> np.ndarray:
    with path.open("rb") as source:
        header = {}
        while line := source.readline():
            fields = line.decode("ascii").split()
            if not fields or fields[0].startswith("#"):
                continue
            header[fields[0].upper()] = fields[1:]
            if fields[0].upper() == "DATA":
                break
        names = [name.lower() for name in header["FIELDS"]]
        counts = [int(c) for c in header.get("COUNT", ["1"] * len(names))]
        kinds = {"F": "f", "I": "i", "U": "u"}
        types = [
            np.dtype(f"<{kinds[kind.upper()]}{size}")
            for kind, size in zip(header["TYPE"], header["SIZE"])
        ]
        if len(names) != len(types) or len(names) != len(counts) or min(counts) < 1:
            raise ValueError("Invalid PCD fields")
        dims = [names.index(name) for name in ("x", "y", "z")]
        if any(counts[i] != 1 for i in dims):
            raise ValueError("PCD XYZ fields must be scalar")
        n = int(header["POINTS"][0]) if "POINTS" in header else int(header["WIDTH"][0]) * int(header["HEIGHT"][0])
        if n < 4:
            raise ValueError("PCD requires at least four points")
        mode = header["DATA"][0].lower()
        if mode == "ascii":
            columns = np.cumsum([0, *counts[:-1]])[dims].tolist()
            xyz = np.loadtxt(source, usecols=columns, dtype=np.float32, ndmin=2)
        elif mode == "binary":
            structure = np.dtype([(f"f{i}", scalar, (c,)) for i, (scalar, c) in enumerate(zip(types, counts))])
            table = np.frombuffer(_read_bytes(source, n * structure.itemsize), dtype=structure, count=n)
            xyz = np.column_stack([table[f"f{i}"][:, 0] for i in dims])
        elif mode == "binary_compressed":
            compressed, expanded = struct.unpack("<II", _read_bytes(source, 8))
            sizes = [scalar.itemsize * c * n for scalar, c in zip(types, counts)]
            if expanded != sum(sizes):
                raise ValueError("Compressed PCD size disagrees with the header")
            data = _lzf_decompress(_read_bytes(source, compressed), expanded)
            offsets = np.cumsum([0, *sizes[:-1]])
            xyz = np.column_stack([np.frombuffer(data, types[i], n, int(offsets[i])) for i in dims])
        else:
            raise ValueError(f"Unsupported PCD DATA mode {mode}")
        if len(xyz) != n:
            raise ValueError(f"Expected {n} points, got {len(xyz)}")
        return xyz


def _read_ply(path: Path) -> np.ndarray:
    with path.open("rb") as source:
        if source.readline().strip() != b"ply":
            raise ValueError("Invalid PLY magic")
        first_data_element = None
        mode, current, count = None, None, 0
        properties = []
        while line := source.readline():
            parts = line.decode("ascii").split()
            if not parts:
                continue
            if parts[0] == "end_header":
                break
            if parts[0] == "format":
                mode = parts[1]
            elif parts[0] == "element":
                current = parts[1]
                amount = int(parts[2])
                if amount and first_data_element is None:
                    first_data_element = current
                if current == "vertex":
                    count = amount
            elif parts[0] == "property" and current == "vertex":
                properties.append((parts[2], PLY_TYPES[parts[1]]))
        else:
            raise ValueError("Missing PLY end_header")
        if count < 4 or first_data_element != "vertex":
            raise ValueError("Expected the PLY vertex block before faces")
        names = [name for name, _ in properties]
        columns = [names.index(name) for name in ("x", "y", "z")]
        if mode == "ascii":
            xyz = np.loadtxt(source, usecols=columns, dtype=np.float32, max_rows=count, ndmin=2)
        elif mode in {"binary_little_endian", "binary_big_endian"}:
            order = "<" if mode == "binary_little_endian" else ">"
            record = np.dtype([(name, order + kind) for name, kind in properties])
            data = np.frombuffer(_read_bytes(source, record.itemsize * count), dtype=record)
            xyz = np.column_stack([data[name] for name in ("x", "y", "z")])
        else:
            raise ValueError(f"Unsupported PLY mode {mode}")
        if len(xyz) != count:
            raise ValueError("Wrong PLY vertex count")
        return xyz


def _read_obj(path: Path) -> np.ndarray:
    points = []
    with path.open(encoding="utf-8") as source:
        for line in source:
            fields = line.split()
            if fields and fields[0] == "v":
                points.append([float(value) for value in fields[1:4]])
    return np.asarray(points, dtype=np.float32)


def read_points(path: Path) -> np.ndarray:
    try:
        suffix = path.suffix.lower()
        readers = {".pcd": _read_pcd, ".ply": _read_ply, ".obj": _read_obj}
        if suffix in readers:
            xyz = readers[suffix](path)
        elif suffix == ".npy":
            xyz = np.load(path, allow_pickle=False)
        elif suffix == ".npz":
            with np.load(path, allow_pickle=False) as data:
                xyz = data["input_xyz"]
        else:
            raise ValueError(f"Unsupported point cloud format {suffix}")
        return observation_xyz({"input_xyz": xyz})
    except (ValueError, IndexError, KeyError, UnicodeError) as error:
        raise ValueError(f"Cannot read {path}: {error}") from error


def read_annotation(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with path.open(encoding="utf-8-sig") as source:
        first = next((line for line in source if line.strip() and not line.lstrip().startswith("#")), "")
        source.seek(0)
        records = np.loadtxt(source, delimiter="," if "," in first else None, ndmin=2, dtype=np.float32)
    if records.shape[1] != 4 or not np.isin(records[:, 3], [0, 1]).all():
        raise ValueError(f"Expected X Y Z and a binary mask column in {path}")
    xyz = observation_xyz({"input_xyz": records[:, :3]})
    mask = records[:, 3].astype(bool)
    if not mask.any():
        raise ValueError(f"Annotated anomalous cloud has an empty mask: {path}")
    return xyz, mask
