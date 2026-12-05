# References (downloaded 2026-11-24)

## terminal-universe/: the paper this project follows
Terminal-Universe: Turning Agent Trajectories into Scalable Terminal Environments (arXiv 2609.04148v1, Qwen / Tsinghua)

- `2609.04148v1.pdf` / `.html`: the paper
- `2609.04148v1.txt`: plain text converted from the HTML. Body and tables are complete, but the B.1 completion prompt is an image in the HTML, so it is missing here.
- `2609.04148v1.pdf.txt`: plain text converted from the PDF. It contains the B.1 completion prompt (lines 1030–1059).
- `prompts/tu_boxes/`: the five appendix prompt boxes the pipeline sends, extracted verbatim from the PDF text by `pipeline/cc/tu_boxes.py`:
  - `intent.txt`: intent recovery (C.1)
  - `completion.txt`: the completion agent (B.1)
  - `judge.txt`: the sufficiency judge (B.3)
  - `single_ws.txt`: Single-WS task generation (C.2)
  - `verifier.txt`: the verifier (Appendix D)

  Cross-WS (C.3) and the multi-round user agent (C.4) are not part of this project.

## nemotron-terminal/: the paper the data comes from
On Data Engineering for Scaling LLM Terminal Capabilities (arXiv 2602.21193, NVIDIA)

- the paper, its HTML and two plain-text conversions
- Note: NVIDIA's Terminus-2 system prompt (the paper's Figure 7) differs from the `terminus-json-plain.txt` bundled with Harbor 0.25.0 in one line only (line 34, about ending a command with a newline).
