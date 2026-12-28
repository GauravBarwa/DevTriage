"""Check the daily notebook entry points without requiring local datasets."""

from pathlib import Path

import nbformat


def test_daily_notebooks():
    folder = Path("notebooks/week1")
    index = (folder / "README.md").read_text()
    for day in range(1, 6):
        (path,) = folder.glob(f"day{day}_*.ipynb")
        assert f"]({path.name})" in index
        book = nbformat.read(path, as_version=4)
        nbformat.validate(book)
        assert book.cells[0].source.startswith(f"# Week 1 · Day {day} ")
        assert book.metadata.kernelspec.name == "devtriage"
        for cell in book.cells:
            if cell.cell_type == "code":
                compile(cell.source, str(path), "exec")
