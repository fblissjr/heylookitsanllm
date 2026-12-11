"""JSONL append-only storage with resume support for batch labeling results."""

import json
from pathlib import Path


def _reject_constant(name: str):
    raise ValueError(f"{name} is not valid JSON")


def _loads(data):
    """Strict JSON: stdlib accepts NaN/Infinity tokens by default; model output
    carrying them is not valid JSON and must not count as a label."""
    return json.loads(data, parse_constant=_reject_constant)


def _dumps(obj) -> str:
    """Compact, UTF-8 as-is (the shape the JSONL files have always had)."""
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def extract_json(text: str) -> str | None:
    """Try to extract valid JSON from model output, handling markdown fences.

    Returns re-serialized JSON string, or None if no valid JSON found.
    """
    text = text.strip()

    # Strip markdown code fences
    if text.startswith('```'):
        lines = text.split('\n')
        if lines[-1].strip() == '```':
            lines = lines[1:-1]
        else:
            lines = lines[1:]
        text = '\n'.join(lines).strip()

    # Try parsing as-is
    try:
        parsed = _loads(text)
        return _dumps(parsed)
    except (ValueError, TypeError):
        pass

    # Try finding JSON object boundaries
    start = text.find('{')
    end = text.rfind('}')
    if start != -1 and end > start:
        try:
            parsed = _loads(text[start:end + 1])
            return _dumps(parsed)
        except (ValueError, TypeError):
            pass

    # Try finding JSON array boundaries
    start = text.find('[')
    end = text.rfind(']')
    if start != -1 and end > start:
        try:
            parsed = _loads(text[start:end + 1])
            return _dumps(parsed)
        except (ValueError, TypeError):
            pass

    return None


def load_processed(output_path: str) -> set[str]:
    """Read existing JSONL file, return set of file hashes for resume.

    Streams line-by-line to avoid loading the entire file into memory.
    """
    path = Path(output_path)
    if not path.exists():
        return set()

    hashes = set()
    with path.open('rb') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                record = _loads(line)
                if h := record.get('file_hash'):
                    hashes.add(h)
            except (ValueError, TypeError):
                continue
    return hashes


def append_result(output_path: str, result: dict) -> None:
    """Append one JSON line to the output file."""
    with open(output_path, 'ab') as f:
        f.write(_dumps(result).encode('utf-8'))
        f.write(b'\n')
