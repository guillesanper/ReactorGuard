"""Modulos del repositorio que un script importa, directa o transitivamente.

Sirve para comprobar que las deps de fichero de un stage de `dvc.yaml` cubren todo
lo que su codigo importa (F5-M1, D5-12: las deps de `ml/models` se declaran por
fichero). Recorre con `ast` los imports absolutos de primer nivel y los de dentro de
funciones; solo sigue los que resuelven a un fichero `.py` del repositorio.
"""

from __future__ import annotations

import ast
from pathlib import Path


def _module_file(repo_root: Path, module: str) -> Path | None:
    """Return the repository file of a dotted module name, or None if it is external."""
    candidate = repo_root.joinpath(*module.split("."))
    if candidate.with_suffix(".py").is_file():
        return candidate.with_suffix(".py")
    if (candidate / "__init__.py").is_file():
        return candidate / "__init__.py"
    return None


def _imported_modules(path: Path) -> set[str]:
    """Return the dotted names a file imports (absolute imports only)."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            names.add(node.module)
            names.update(f"{node.module}.{alias.name}" for alias in node.names)
    return names


def repo_imports(repo_root: Path, scripts: list[str]) -> set[str]:
    """Return the repository files (posix, relative) that the scripts reach by import.

    Args:
        repo_root: Repository root.
        scripts: Entry scripts, relative to repo_root.

    Returns:
        Every repository file reached, the scripts included.
    """
    pending = [repo_root / script for script in scripts]
    seen: set[Path] = set()
    while pending:
        path = pending.pop()
        if path in seen:
            continue
        seen.add(path)
        for module in _imported_modules(path):
            target = _module_file(repo_root, module)
            if target is not None and target not in seen:
                pending.append(target)
    return {path.relative_to(repo_root).as_posix() for path in seen}
