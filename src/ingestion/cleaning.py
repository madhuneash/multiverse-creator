"""Text cleaning and chapter detection shared by the PDF and web loaders."""
from __future__ import annotations

import re
import unicodedata
from collections import Counter

from src.models import Chapter
from src.utils import norm

_ROMAN = r"[IVXLC]+"
_WORDS = (
    "one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
    "seventeen eighteen nineteen twenty thirty forty fifty sixty seventy eighty ninety"
).split()
_WORD_VALUES = {w: i + 1 if i < 20 else (i - 17) * 10 for i, w in enumerate(_WORDS)}
_ORDINALS = "first second third fourth fifth sixth seventh eighth ninth tenth".split()
_NUM = rf"(?:\d{{1,3}}|{_ROMAN}|(?:{'|'.join(_WORDS)})(?:[- ](?:{'|'.join(_WORDS[:9])}))?)"

CHAPTER_RE = re.compile(
    rf"^\s*(?:#{{1,6}}\s*)?[*_]*(?:"
    rf"(?:chapter|chap\.|book|part|canto|volume|episode)\s+(?P<num>{_NUM})\b(?P<rest>.{{0,80}})"
    rf"|(?P<ord>{'|'.join(_ORDINALS)})\s+chapter\b.{{0,60}}"
    rf"|(?P<named>prologue|epilogue|interlude|introduction|preface|foreword|afterword)\b.{{0,50}}"
    rf")\s*$",
    re.I,
)
_BARE_NUM_RE = re.compile(rf"^\s*(?:#{{1,6}}\s*)?({_ROMAN}|\d{{1,3}})\.?\s*$")
_PAGE_NUM_RE = re.compile(r"^\W*(?:page\s+)?(?:\d{1,4}|[ivxlc]{1,7})(?:\s*(?:of|/)\s*\d+)?\W*$", re.I)
_AD_RE = re.compile(
    r"^\W*(?:advertisements?|sponsored(?: content)?|share this|subscribe\b.{0,60}|sign up\b.{0,60}"
    r"|(?:next|previous|prev) chapter|table of contents|back to top|report (?:chapter|error).{0,40}"
    r"|(?:please )?(?:support|donate|follow) (?:us|me|the author)\b.{0,80}|log ?in|register"
    r"|(?:copyright|©|all rights reserved)\b.{0,120}|(?:https?://|www\.)\S+"
    r"|read (?:more|latest chapters?)\b.{0,60}|click here\b.{0,60}|.{0,40}\bpatreon\.com\b.{0,60})\W*$",
    re.I,
)
SCENE_BREAK = "* * *"
_SCENE_RE = re.compile(r"^\s*(?:(?:[*•~#=_\-–—⁂◆◇]\s*){3,}|⁂|#|\*)\s*$")


def is_chapter_heading(line: str) -> bool:
    line = line.strip()
    m = CHAPTER_RE.match(line) if 0 < len(line) <= 100 else None
    if not m:
        return False
    # "Part one of the plan was simple." is a sentence, not a heading.
    rest = (m.group("rest") or "").strip(" *_")
    return not (rest[:1].islower() or (rest.endswith((".", ",", ";")) and len(rest.split()) > 6))


def is_page_number(line: str) -> bool:
    return bool(_PAGE_NUM_RE.match(line.strip()))


def _roman(s: str) -> int:
    vals = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100}
    total = 0
    for a, b in zip(s, s[1:] + " "):
        total += -vals[a] if b in vals and vals[a] < vals[b] else vals[a]
    return total


def parse_number(token: str) -> int | None:
    token = token.strip().lower()
    if token.isdigit():
        return int(token)
    if token in _ORDINALS:
        return _ORDINALS.index(token) + 1
    parts = re.split(r"[- ]", token)
    if all(p in _WORD_VALUES for p in parts):
        return sum(_WORD_VALUES[p] for p in parts)
    return _roman(token.upper()) if re.fullmatch(_ROMAN, token.upper()) else None


# --- PDF page furniture ---------------------------------------------------------------------
def strip_running_lines(pages: list[list[list[str]]]) -> list[list[list[str]]]:
    """Remove headers, footers and page numbers. pages -> blocks -> lines."""
    def key(line: str) -> str:
        return re.sub(r"\d+|\b[ivxlc]+\b", "#", line.strip().lower())

    def edges(blocks: list[list[str]]) -> set[tuple[int, int]]:
        flat = [(b, l) for b, lines in enumerate(blocks) for l in range(len(lines))]
        return set(flat[:2] + flat[-2:])

    counts: Counter[str] = Counter()
    for blocks in pages:
        counts.update({key(blocks[b][l]) for b, l in edges(blocks)})
    threshold = max(3, int(len(pages) * 0.12))

    out: list[list[list[str]]] = []
    prev_headings: set[str] = set()
    for blocks in pages:
        edge = edges(blocks)
        headings: set[str] = set()
        kept: list[list[str]] = []
        for b, lines in enumerate(blocks):
            keep: list[str] = []
            for l, line in enumerate(lines):
                if (b, l) in edge:
                    if is_chapter_heading(line):
                        # A running "Chapter 3" repeats page after page; keep only the first.
                        headings.add(line.strip().lower())
                        if line.strip().lower() in prev_headings:
                            continue
                    elif is_page_number(line) or (counts[key(line)] >= threshold and len(line) < 90):
                        continue
                keep.append(line)
            if keep:
                kept.append(keep)
        prev_headings = headings or prev_headings
        out.append(kept)
    return out


def join_lines(lines: list[str], width: int) -> list[str]:
    """Rebuild paragraphs from hard-wrapped lines, undoing end-of-line hyphenation."""
    paras: list[str] = []
    cur = ""
    for raw in lines:
        line = raw.strip()
        if not line:
            continue
        if is_chapter_heading(line) or _SCENE_RE.match(line):
            if cur:
                paras.append(cur)
            paras.append(line)
            cur = ""
            continue
        if cur.endswith("-") and line[:1].islower() and cur[-2:-1].isalpha():
            cur = cur[:-1] + line
        else:
            cur = f"{cur} {line}".strip()
        if len(line) < width * 0.65 and re.search(r"[.!?…][\"'”’)]*$", line):
            paras.append(cur)
            cur = ""
    if cur:
        paras.append(cur)
    return paras


def merge_across_pages(paras: list[str]) -> list[str]:
    """Rejoin a sentence that was split by a page break."""
    out: list[str] = []
    for p in paras:
        if (
            out and p[:1].islower()
            and not re.search(r"[.!?…:][\"'”’)]*$", out[-1])
            and not is_chapter_heading(out[-1]) and not _SCENE_RE.match(out[-1])
        ):
            out[-1] = out[-1][:-1] + p if out[-1].endswith("-") else f"{out[-1]} {p}"
        else:
            out.append(p)
    return out


# --- Generic --------------------------------------------------------------------------------
def clean_text(text: str) -> str:
    """Remove boilerplate lines and normalise whitespace and scene breaks."""
    m = re.search(r"\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG.*?\*\*\*", text, re.I | re.S)
    if m:
        text = text[m.end():]
    m = re.search(r"\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG", text, re.I)
    if m:
        text = text[: m.start()]
    # PDF fonts often store "fi", "ff" and similar as one joined character.
    text = re.sub("[\ufb00-\ufb06]", lambda c: unicodedata.normalize("NFKC", c.group()), text)
    text = text.replace("\u00ad", "").replace("\u00a0", " ").replace("\r\n", "\n").replace("\x00", "")
    lines = []
    for line in text.split("\n"):
        if _SCENE_RE.match(line):
            line = SCENE_BREAK
        elif _AD_RE.match(line):
            continue
        lines.append(re.sub(r"[ \t]+", " ", line).strip())
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def _heading_key(line: str) -> tuple[str, int | None]:
    """Identity of a heading without its subtitle, e.g. ('chapter', 28) or ('foreword', None)."""
    m = CHAPTER_RE.match(line.strip())
    if not m:
        return norm(line), None
    token = m.group("num") or m.group("ord")
    word = re.sub(r"[^a-z]", "", (m.group("named") or line.strip(" #*_").split()[0]).lower())
    return ("chapter" if m.group("ord") else word), parse_number(token) if token else None


def drop_contents_page(lines: list[str], heads: list[int]) -> list[int]:
    """Remove a leading table of contents from the headings.

    Its last entry can be followed by other front matter, such as a list of illustrations, which
    makes that entry look like a real chapter.
    """
    ends = heads[1:] + [len(lines)]
    run = 0
    while run < len(heads) and len("\n".join(lines[heads[run] + 1 : ends[run]]).strip()) < 40:
        run += 1
    later = {_heading_key(lines[h]) for h in heads[run + 1 :]}
    if run >= 3 and run < len(heads) and _heading_key(lines[heads[run]]) in later:
        run += 1
    return heads[run:] if run >= 3 and run < len(heads) else heads


def split_chapters(text: str) -> list[Chapter]:
    """Split a full text on headings; falls back to bare numerals, then one chapter."""
    lines = text.split("\n")
    heads = [i for i, l in enumerate(lines) if is_chapter_heading(l)]
    if len(heads) < 2:
        bare = [
            i for i, l in enumerate(lines)
            if (m := _BARE_NUM_RE.match(l)) and (i == 0 or not lines[i - 1].strip())
            and parse_number(m.group(1))
        ]
        nums = [parse_number(_BARE_NUM_RE.match(lines[i]).group(1)) for i in bare]
        if len(bare) >= 3 and nums == list(range(nums[0], nums[0] + len(nums))):
            heads = bare
    if not heads:
        return [Chapter(num=1, title="Full text", text=text.strip())] if text.strip() else []

    first_heading = heads[0]
    heads = drop_contents_page(lines, heads)
    sections: list[tuple[str, str]] = []
    front = "\n".join(lines[:first_heading]).strip()
    if len(front) > 1500:
        sections.append(("Opening", front))
    for start, end in zip(heads, heads[1:] + [len(lines)]):
        title = lines[start].strip(" #*_")
        body = "\n".join(lines[start + 1 : end]).strip()
        first, _, remainder = body.partition("\n")
        first = first.strip(" #*_")
        if 0 < len(first) <= 70 and not re.search(r"[.!?,;\"”]$", first) and first != SCENE_BREAK and remainder.strip():
            title, body = f"{title}: {first}", remainder.strip()  # subtitle on its own line
        sections.append((title, body))
    return number_chapters(sections)


def number_chapters(sections: list[tuple[str, str]], min_chars: int = 200) -> list[Chapter]:
    """Drop contents-page stubs, then use the book's own numbering when it is consistent."""
    solid = [(t, b) for t, b in sections if len(b) >= min_chars]
    solid = solid or [(t, b) for t, b in sections if b.strip()]
    nums: list[int | None] = []
    for title, _ in solid:
        m = CHAPTER_RE.match(title) or re.match(rf"^(?P<num>{_NUM})\b[.:\s]*", title, re.I)
        g = m.groupdict() if m else {}
        token = g.get("num") or g.get("ord")
        nums.append(parse_number(token) if token else None)
    real = [n for n in nums if n is not None]
    if real and all(a < b for a, b in zip(real, real[1:])):
        filled: list[int] = []
        for i, n in enumerate(nums):
            if n is None:
                upcoming = next((x for x in nums[i:] if x is not None), None)
                gap = next(j for j, x in enumerate(nums[i:] + [0]) if x is not None)
                n = max(0, upcoming - gap) if upcoming is not None else filled[-1] + 1
            filled.append(n)
        if all(a < b for a, b in zip(filled, filled[1:])):
            return [Chapter(num=n, title=t, text=b) for n, (t, b) in zip(filled, solid)]
    return [Chapter(num=i, title=t, text=b) for i, (t, b) in enumerate(solid, 1)]
