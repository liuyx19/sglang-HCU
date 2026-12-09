#!/usr/bin/env python3
"""Record the identities of the shared libraries built into the image."""
from hashlib import sha256
from importlib.util import find_spec
import json
from pathlib import Path
import sys


def digest(path):
    hasher = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def seal(root):
    release_path = root / "release.json"
    manifest_path = root / "manifest.json"
    release = json.loads(release_path.read_bytes())
    previous = json.loads(manifest_path.read_bytes())["files"]
    plan_path = root / "experiment/release/controls/suite-plan.json"
    plan = json.loads(plan_path.read_bytes())

    deepgemm = find_spec("deepgemm")
    if deepgemm is None or not deepgemm.origin:
        raise SystemExit("The gfx936 DeepGEMM wheel must be installed before sealing the image")
    native_mhc = Path(deepgemm.origin).with_name("_k_gfx936.cpython-310-x86_64-linux-gnu.so")
    original_path, original_digest = plan["three"]["mhc_parent"]
    changes = {original_path: str(native_mhc), original_digest: digest(native_mhc)}
    for relative, old_digest in previous.items():
        path = root / relative
        if path.suffix == ".so":
            changes[old_digest] = digest(path)
    changes = {old: new for old, new in changes.items() if old != new}

    # Rewrite library and plugin fingerprints referenced by runtime plans.
    cards = [root / path for path in previous if Path(path).suffix in {".json", ".py", ".sh"}]
    while changes:
        next_changes = {}
        for card in cards:
            original = card.read_bytes()
            updated = original
            for old, new in changes.items():
                updated = updated.replace(old.encode(), new.encode())
            if updated != original:
                card.write_bytes(updated)
                next_changes[sha256(original).hexdigest()] = sha256(updated).hexdigest()
        changes = {old: new for old, new in next_changes.items() if old != new}

    experiment = root / "experiment"
    plan = json.loads(plan_path.read_bytes())
    mega = experiment / plan["fused_expert"]["file"].removeprefix("/experiment/")
    flash = experiment / plan["flashmla_r20"]["library"].removeprefix("/experiment/")
    release["full_megamoe_sha256"] = digest(mega)
    release["flashmla_sha256"] = digest(flash)
    release["packaged_plan_sha256"] = digest(plan_path)
    write_json(release_path, release)

    files = {
        path.relative_to(root).as_posix(): digest(path)
        for path in sorted(root.rglob("*"))
        if path.is_file() and path != manifest_path
    }
    write_json(manifest_path, {"files": files})


if __name__ == "__main__":
    seal(Path(sys.argv[1]))
