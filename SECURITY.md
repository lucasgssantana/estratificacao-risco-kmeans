# Data protection

This repository contains code, configuration and aggregated results only.
No file here holds a participant's responses, scores or identifiers.

* Participant-level data stay with the research team. They are identified in
  `config/inputs_sha256.json` by their SHA-256 digests, so the code can confirm
  it is running on the approved files without the files being published.
* Every analysis writes group-level summaries. Figures are drawn from those
  summaries; the dot plot of the severity axis is built from bin counts.
* `.gitignore` blocks the private file names and spreadsheet formats.

If you find anything in this repository that could identify a participant,
please do not open a public issue. Write to the maintainer through the contact
on the GitHub profile, and the material will be removed and the history
rewritten.

## Data access

Researchers who want to reproduce the analyses from the responses can request
access from the research team. Access follows the terms of the participants'
consent and the ethics approval of the original data collection.
