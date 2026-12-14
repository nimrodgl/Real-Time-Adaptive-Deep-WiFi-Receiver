# SPDX-License-Identifier: MIT
"""CSV and LaTeX table output utilities."""
import csv
from pathlib import Path

def write_csv(path,rows):
    if not rows:return
    with Path(path).open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)




