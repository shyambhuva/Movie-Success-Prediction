"""Convert a percent-format .py (# %% cells) into an .ipynb."""
import sys
import nbformat as nbf


def convert(src_path, out_path):
    text = open(src_path, encoding="utf-8").read()
    cells = []
    kind = None
    buf = []

    def flush():
        nonlocal buf, kind
        if kind is None:
            buf = []
            return
        body = "\n".join(buf).strip("\n")
        if not body:
            buf = []
            return
        if kind == "markdown":
            lines = []
            for ln in body.splitlines():
                if ln.startswith("# "):
                    lines.append(ln[2:])
                elif ln == "#":
                    lines.append("")
                else:
                    lines.append(ln)
            cells.append(nbf.v4.new_markdown_cell("\n".join(lines)))
        else:
            cells.append(nbf.v4.new_code_cell(body))
        buf = []

    for line in text.splitlines():
        if line.startswith("# %% [markdown]"):
            flush()
            kind = "markdown"
        elif line.startswith("# %%"):
            flush()
            kind = "code"
        else:
            buf.append(line)
    flush()

    nb = nbf.v4.new_notebook(cells=cells)
    nb.metadata.kernelspec = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    # strip ids for cleaner diffs are fine to keep; validate and write
    nbf.write(nb, out_path)
    print(f"wrote {out_path} ({len(cells)} cells)")


if __name__ == "__main__":
    convert(sys.argv[1], sys.argv[2])
