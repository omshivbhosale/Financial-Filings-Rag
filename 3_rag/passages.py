"""Split chunks into small, self-describing passages for search.

Why: chunks.csv cuts each report every ~1,500 characters. That often leaves a table's title ("Consolidated
Balance Sheets") in the previous chunk, so the table itself never says what it is. The embedding model also
reads only its first 256 tokens, so rows low in a long chunk are invisible to it.

Each passage therefore carries the company, section, table title and column headings. Search runs on the
passages; the LLM still receives the full chunk each passage came from, so chunk IDs and citations are unchanged.
"""
import re

import pandas as pd

MAX_CHARS = 600
NOISE = re.compile(r"^(\d{1,3}|table of contents|part i+v?|item \d+[a-c]?(, .*)?|\(continued\)|.*form 10-k \| \d+|"
                   r"see accompanying.*|the accompanying notes.*|refer to accompanying.*)$", re.IGNORECASE)
TABLE_TITLE = re.compile(r"(consolidated|statements? of|balance sheets?|income statements|results of operations)", re.IGNORECASE)
PERIOD = re.compile(r"^(\(?(in|dollars in|\$ in) (millions|thousands).*|(fiscal )?(years?|three months) ended.*|"
                    r"(january|february|march|april|may|june|july|august|september|october|november|december) \d+,?)$",
                    re.IGNORECASE)
COLUMN = re.compile(r"(19|20)\d\d")


def is_column_row(line):
    """True for rows such as "2026 | 2025 | 2024" or "Jan 25, 2026 | Jan 26, 2025 | Change"."""
    cells = [c.strip() for c in line.split("|")]
    years = sum(bool(COLUMN.search(c)) for c in cells)
    return years >= 2 and all(len(c) < 45 for c in cells) and not re.search(r"\d,\d{3}\b", line)


class _Context:
    """Remembers the latest table title, sub-heading and column row while reading a report in order."""

    def __init__(self):
        self.title = self.sub = self.columns = self.previous = ""

    def read(self, line):
        # Microsoft's headings are split after their first letters: "INC" + "OME STATEMENTS"
        if re.fullmatch(r"[A-Z]{1,4}", self.previous) and line.isupper():
            line = self.previous + line
        self.previous = line
        if NOISE.match(line):
            return
        if "|" in line:
            if is_column_row(line):
                self.columns = line
        elif PERIOD.match(line):
            return
        elif len(line) >= 60 or TABLE_TITLE.search(line):
            self.title, self.sub, self.columns = line[-200:], "", ""
        elif re.search(r"[A-Za-z]{3}", line):
            self.sub = line

    def header(self):
        # An ordinary paragraph above a table is not its title; keep only lines that introduce a table
        introduces = (len(self.title) < 60 or self.title.endswith(":")
                      or re.search(r"as follows|following table", self.title))
        return " > ".join(p for p in (self.title if introduces else "", self.sub) if p), self.columns


def build_passages(chunks, companies):
    """Return one row per passage: passage_id, chunk_id, ticker, section, table, text."""
    rows = []
    for (ticker, section), group in chunks.groupby(["ticker", "section"], sort=False):
        context = _Context()
        for chunk in group.itertuples():
            buffer, size, n = [], 0, 0
            start = context.header()

            def save():
                nonlocal buffer, size, n
                body = "\n".join(buffer).strip()
                if body:
                    head, table = f"{companies[ticker]} | {section}", ""
                    if "|" in body:                       # prose already explains itself; tables do not
                        title, columns = start
                        table = title
                        head += f"\n{title}" if title and title not in body else ""
                        head += f"\n{columns}" if columns and columns not in body else ""
                    rows.append({"passage_id": f"{chunk.chunk_id}#{n}", "chunk_id": chunk.chunk_id,
                                 "ticker": ticker, "section": section, "table": table, "text": f"{head}\n{body}"})
                    n += 1
                buffer, size = [], 0

            for line in str(chunk.text).split("\n"):
                line = line.strip()
                if not line:
                    continue
                # long paragraphs are cut at sentence ends
                for part in ([line] if len(line) <= MAX_CHARS else re.split(r"(?<=[.;]) ", line)):
                    if buffer and size + len(part) > MAX_CHARS:
                        save()
                        start = context.header()
                    context.read(part)
                    if not buffer:
                        start = context.header() if "|" not in part else start
                    buffer.append(part)
                    size += len(part) + 1
            save()
    return pd.DataFrame(rows)
