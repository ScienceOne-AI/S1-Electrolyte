import os
import re
import unittest
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
UPSTREAM_ROOT = ROOT / "baselines" / "upstream"
TEXT_SUFFIXES = {
    "",
    ".cff",
    ".json",
    ".md",
    ".py",
    ".sh",
    ".tex",
    ".toml",
    ".txt",
    ".yaml",
    ".yml",
}


def _is_under(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def _text_files(include_upstream: bool) -> list[Path]:
    paths = []
    for path in ROOT.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in TEXT_SUFFIXES:
            continue
        if not include_upstream and _is_under(path, UPSTREAM_ROOT):
            continue
        paths.append(path)
    return paths


def _private_fragments() -> tuple[str, ...]:
    fragments = {Path.home().name, ROOT.parent.name}
    fragments.update(os.environ.get("TIDE_ANON_DENYLIST", "").split(","))
    return tuple(
        sorted(fragment.strip().lower() for fragment in fragments if len(fragment.strip()) >= 4)
    )


class AnonymityTest(unittest.TestCase):
    def test_first_party_release_has_no_private_identifiers(self):
        home_path = re.compile(r"/(?:data/)?home/[A-Za-z0-9._-]+|/Users/[A-Za-z0-9._-]+")
        email = re.compile(r"[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}", re.IGNORECASE)
        private_fragments = _private_fragments()
        findings = []
        for path in _text_files(include_upstream=False):
            text = path.read_text(encoding="utf-8", errors="replace")
            lowered = text.lower()
            if (
                home_path.search(text)
                or email.search(text)
                or any(fragment in lowered for fragment in private_fragments)
            ):
                findings.append(str(path.relative_to(ROOT)))
        self.assertEqual(findings, [])

    def test_no_file_name_contains_private_identifiers(self):
        private_fragments = _private_fragments()
        findings = [
            str(path.relative_to(ROOT))
            for path in ROOT.rglob("*")
            if any(fragment in path.name.lower() for fragment in private_fragments)
        ]
        self.assertEqual(findings, [])

    def test_third_party_snapshots_have_no_developer_home_paths(self):
        home_path = re.compile(r"/(?:data/)?home/[A-Za-z0-9._-]+|/Users/[A-Za-z0-9._-]+")
        findings = []
        for path in _text_files(include_upstream=True):
            if not _is_under(path, UPSTREAM_ROOT):
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
            if home_path.search(text):
                findings.append(str(path.relative_to(ROOT)))
        self.assertEqual(findings, [])

    def test_checkpoint_metadata_is_anonymous(self):
        forbidden = (*_private_fragments(), "/data/home/", "/home/", "/users/")
        findings = []
        for path in (ROOT / "checkpoints").rglob("*.pt"):
            payload = torch.load(path, map_location="cpu", weights_only=False)
            metadata = repr(payload.get("config", {})).lower()
            if any(value.lower() in metadata for value in forbidden):
                findings.append(str(path.relative_to(ROOT)))
        self.assertEqual(findings, [])

    def test_manuscripts_use_anonymous_author_fields(self):
        manuscripts = list((ROOT / "aaai").glob("main.tex"))
        manuscripts.extend((ROOT / "aaai").glob("si.tex"))
        manuscripts.extend((ROOT / "aaai").glob("TIDE__*/main*.tex"))
        manuscripts.extend((ROOT / "aaai").glob("TIDE__*/SI.tex"))
        for path in manuscripts:
            with self.subTest(path=path.name):
                author_fields = re.findall(r"\\author\{([^}]*)\}", path.read_text(encoding="utf-8"))
                self.assertTrue(author_fields)
                self.assertTrue(all("anonymous" in value.lower() for value in author_fields))


if __name__ == "__main__":
    unittest.main()
