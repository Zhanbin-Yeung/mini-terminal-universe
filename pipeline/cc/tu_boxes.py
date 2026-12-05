"""Extract TU's prompt boxes verbatim from the paper's PDF text (references/terminal-universe/2609.04148v1.pdf.txt).

The pipeline sends each box whole, as printed, with its section headings (ROLE & INSTRUCTION, RUNTIME INPUT, OUTPUT
CONTRACT, ...). A box runs from its "PROMPT <title>" line to its last line; dropped are only the title line itself, its
"(continued)" repeats at page breaks, page markers and page numbers. Line breaks are the paper's. The PDF text is not
part of the repository (see references/README.md); the extracted boxes are.

    python3 -m pipeline.cc.tu_boxes   # writes references/terminal-universe/prompts/tu_boxes/<stage>.txt
"""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "references/terminal-universe/2609.04148v1.pdf.txt"
OUT = ROOT / "references/terminal-universe/prompts/tu_boxes"
# stage -> (title line, last line of the box)
BOXES = {
    "completion": ("PROMPT Environment Completion", "requested by the task."),
    "judge": ("PROMPT Workspace Sufficiency Judge", '"missing_critical": ["path or fact"]'),
    "intent": ("PROMPT Intent Recovery", "- Extract only the strongest constraints and do not duplicate them in the goal."),
    "single_ws": ("PROMPT Single-WS Synthesis", "<WORKSPACE_FILE_INVENTORY>"),
    "verifier": ("PROMPT Agentic Verifier Construction", '"detail": "2-4 sentences of file-level evidence."'),
}
CLOSE = {"judge": "}", "verifier": "}"}  # the JSON's closing brace follows the named line


def extract(stage: str) -> str:
    lines = SRC.read_text().splitlines()
    title, last = BOXES[stage]
    i = lines.index(title)
    j = next(k for k in range(i, len(lines)) if lines[k].strip() == last)
    if stage in CLOSE:
        j = next(k for k in range(j, len(lines)) if lines[k].strip() == CLOSE[stage])
    keep = []
    for l in lines[i + 1: j + 1]:
        if l.startswith("===== PAGE") or not l.strip() or re.fullmatch(r"\d{1,3}", l.strip()) \
                or l.strip() == f"{title} (continued)":
            continue
        keep.append(l)
    return "\n".join(keep) + "\n"


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for s in BOXES:
        (OUT / f"{s}.txt").write_text(extract(s))
        print(s, len(extract(s)))
