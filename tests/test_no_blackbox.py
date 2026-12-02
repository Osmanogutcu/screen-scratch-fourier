"""Uretim kodunda (src/, app/, main.py) kara kutu kutuphanelerin (cv2, skimage, scipy)
import edilmedigini garanti eden koruma testi."""
import ast
from pathlib import Path

FORBIDDEN = {"cv2", "skimage", "scipy"}
ROOT = Path(__file__).resolve().parent.parent


def _iter_prod_files():
    for folder in ("src", "app"):
        d = ROOT / folder
        if d.exists():
            yield from d.rglob("*.py")
    yield ROOT / "main.py"


def test_no_blackbox_imports():
    violations = []
    for path in _iter_prod_files():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    if top in FORBIDDEN:
                        violations.append(f"{path.relative_to(ROOT)}:{node.lineno}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                if top in FORBIDDEN:
                    violations.append(f"{path.relative_to(ROOT)}:{node.lineno}: from {node.module} import ...")
    assert not violations, "Yasakli kutuphane importu bulundu:\n" + "\n".join(violations)
