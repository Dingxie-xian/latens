"""Package the buildable sources, notices and record of an exact release artifact."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--artifact", type=Path, required=True)
    args = parser.parse_args()
    if not args.artifact.is_file():
        parser.error("Build the corresponding AAR or APK first")
    root = Path(__file__).resolve().parents[1]
    files = [root / name for name in (
        "build.gradle", "settings.gradle", "gradle.properties", "consumer-rules.pro",
        "gradlew", "gradlew.bat", "LICENSE", "README.md", "THIRD_PARTY_LICENSES.md", ".gitignore",
    )]
    for folder in ("gradle", "src", "vendor", "tools", "docs"):
        files.extend(path for path in (root / folder).rglob("*")
                     if path.is_file() and "__pycache__" not in path.parts)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    manifest = {"artifact": {"file": args.artifact.name, "sha256": sha256(args.artifact)}, "files": {}}
    with ZipFile(args.output, "w", compression=ZIP_DEFLATED) as archive:
        for path in sorted(files):
            name = path.relative_to(root).as_posix()
            data = path.read_bytes()
            manifest["files"][name] = hashlib.sha256(data).hexdigest()
            archive.writestr(name, data)
        archive.writestr("SOURCE_MANIFEST.json", json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
