#!/usr/bin/env python3
"""Write a liberty that holds only the drive-1 single-output logic cells of sky130_fd_sc_hd, for the mapping of
make_netlists.sh and the proof of prove.sh.

Usage: drive1_lib.py <liberty of sky130_fd_sc_hd> <out.lib>
Prints the number and the names of the cells kept.
"""
import re
import sys

KEEP = re.compile(r"(a\d+[a-z0-9]*|o\d+[a-z0-9]*|and\d[a-z]*|or\d[a-z]*|nand\d[a-z]*|nor\d[a-z]*|inv|mux2|mux2i|maj3|"
                  r"xor2|xnor2|buf)_1")
CELL = re.compile(r'\n    cell \("sky130_fd_sc_hd__([a-z0-9_]+)"\) \{')


def group_end(text, start):
    """The index of the brace that closes the group whose opening brace is the first one at or after start."""
    depth = 0
    for k in range(text.index("{", start), len(text)):
        if text[k] == "{":
            depth += 1
        elif text[k] == "}":
            depth -= 1
            if depth == 0:
                return k
    sys.exit("unbalanced braces in the liberty")


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    text = open(sys.argv[1]).read()
    cells = list(CELL.finditer(text))
    out, names = [text[:cells[0].start()]], []
    for m in cells:
        if KEEP.fullmatch(m.group(1)):
            out.append(text[m.start():group_end(text, m.start()) + 1])
            names.append(m.group(1))
    out.append("\n}\n")
    with open(sys.argv[2], "w") as f:
        f.write("".join(out))
    print(len(names), "cells:", " ".join(names))


if __name__ == "__main__":
    main()
