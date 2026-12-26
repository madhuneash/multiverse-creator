"""Loaders: PDF files and web books (single page or multi-chapter index)."""
from __future__ import annotations

import re
import statistics
import time
import urllib.robotparser
from collections.abc import Callable
from pathlib import Path
from typing import Literal
from urllib.parse import urldefrag, urljoin, urlparse

import pymupdf
import httpx
import trafilatura
from bs4 import BeautifulSoup

from src.ingestion.cleaning import (
    clean_text, is_chapter_heading, join_lines, merge_across_pages, number_chapters,
    split_chapters, strip_running_lines,
)
from src.models import Chapter

Progress = Callable[[float, str], None]
WebMode = Literal["auto", "single", "index"]
_UA = "Mozilla/5.0 (compatible; BookReader/1.0)"
_CHAPTER_LINK = re.compile(
    r"(?:chapter|chap|ch|episode|part|prologue|epilogue|interlude)[\s._/-]*(?:\d+|[ivxlc]+\b)?", re.I
)
_FRONT_MATTER = re.compile(r"^(?:cover|title page|copyright|contents|table of contents|dedication|"
                           r"acknowledge?ments?|about the author|also by|index|bibliography|half title)\b", re.I)


class IngestionError(RuntimeError):
    """The source could not be turned into readable text."""


# --- PDF ------------------------------------------------------------------------------------
def load_pdf(path: Path) -> tuple[str, list[Chapter]]:
    """Return (title, chapters) for a text-based PDF."""
    try:
        doc = pymupdf.open(path)
    except Exception as e:
        raise IngestionError(f"Could not open {path.name} as a PDF: {e}") from e
    with doc:
        if doc.needs_pass:
            raise IngestionError(f"{path.name} is password-protected.")
        pages: list[list[list[str]]] = []
        for page in doc:
            blocks = []
            for b in page.get_text("blocks", sort=True):
                if b[6] == 0:  # text, not image
                    lines = [l for l in b[4].split("\n") if l.strip()]
                    if lines:
                        blocks.append(lines)
            pages.append(blocks)
        toc = doc.get_toc(simple=True)
        title = (doc.metadata or {}).get("title") or ""
    if sum(len(l) for p in pages for b in p for l in b) < 40 * max(1, len(pages)):
        raise IngestionError(
            f"{path.name} contains almost no text. It is probably scanned; run OCR on it first."
        )
    if len(title.strip()) < 3 or re.search(r"\.(?:docx?|indd|pdf|qxd)\b|untitled|microsoft word", title, re.I):
        title = re.sub(r"[_\-]+", " ", path.stem).strip()

    pages = strip_running_lines(pages)
    lengths = [len(l) for p in pages for b in p for l in b]
    width = int(statistics.quantiles(lengths, n=10)[7]) if len(lengths) > 10 else 60

    def text_of(selected: list[list[list[str]]]) -> str:
        paras = [para for p in selected for b in p for para in join_lines(b, width)]
        return clean_text("\n\n".join(merge_across_pages(paras)))

    chapters = split_chapters(text_of(pages))
    if len(chapters) < 3:  # headings not recognisable in the text: trust the PDF's bookmarks
        level_counts = {lvl: sum(1 for t in toc if t[0] == lvl) for lvl in (1, 2)}
        level = 1 if level_counts[1] >= 3 else 2
        marks = [(t, p) for lvl, t, p in toc if lvl == level and p > 0 and not _FRONT_MATTER.match(t.strip())]
        if len(marks) >= 3:
            ends = [p for _, p in marks[1:]] + [len(pages) + 1]
            sections = [(t.strip(), text_of(pages[p - 1 : max(p, e - 1)])) for (t, p), e in zip(marks, ends)]
            chapters = number_chapters(sections)
    return title.strip(), chapters


# --- Web ------------------------------------------------------------------------------------
class _Fetcher:
    """Polite HTTP client: honours robots.txt and pauses between requests."""

    def __init__(self, delay: float = 0.7):
        self.client = httpx.Client(headers={"User-Agent": _UA}, follow_redirects=True, timeout=30)
        self.delay = delay
        self._robots: dict[str, urllib.robotparser.RobotFileParser | None] = {}
        self._last = 0.0

    def _allowed(self, url: str) -> bool:
        parts = urlparse(url)
        root = f"{parts.scheme}://{parts.netloc}"
        if root not in self._robots:
            parser = None
            try:
                r = self.client.get(f"{root}/robots.txt")
                if r.status_code == 200:
                    parser = urllib.robotparser.RobotFileParser()
                    parser.parse(r.text.splitlines())
            except httpx.HTTPError:
                pass
            self._robots[root] = parser
        parser = self._robots[root]
        return parser is None or parser.can_fetch(_UA, url)

    def get(self, url: str) -> str:
        if urlparse(url).scheme not in {"http", "https"}:
            raise IngestionError("Only http:// and https:// URLs are supported.")
        if not self._allowed(url):
            raise IngestionError(f"{urlparse(url).netloc} does not allow automated access to this page.")
        time.sleep(max(0.0, self.delay - (time.monotonic() - self._last)))
        for attempt in range(3):
            try:
                r = self.client.get(url)
                self._last = time.monotonic()
                if r.status_code in {429, 503} and attempt < 2:
                    time.sleep(5 * (attempt + 1))
                    continue
                r.raise_for_status()
                return r.text
            except httpx.HTTPStatusError as e:
                raise IngestionError(f"{url} returned HTTP {e.response.status_code}.") from e
            except httpx.HTTPError as e:
                if attempt == 2:
                    raise IngestionError(f"Could not fetch {url}: {e}") from e
        raise IngestionError(f"Could not fetch {url}.")


def extract_page_text(html: str) -> str:
    """Main text of a page, keeping headings. BeautifulSoup covers what trafilatura misses."""
    text = trafilatura.extract(
        html, output_format="markdown", include_comments=False, include_tables=False,
        include_links=False, include_images=False, favor_recall=True,
    ) or ""
    soup = BeautifulSoup(html, "lxml")
    for tag in soup(["script", "style", "nav", "header", "footer", "aside", "form", "iframe", "noscript", "button"]):
        tag.decompose()
    for tag in soup.select("[class*=advert], [id*=advert], [class*=sidebar], [class*=comment], [class*=share-]"):
        if not tag.decomposed:
            tag.decompose()
    root = soup.find("article") or soup.find("main") or soup.body or soup
    blocks = [
        el.get_text(" ", strip=True)
        for el in root.find_all(["h1", "h2", "h3", "h4", "p", "blockquote", "hr", "pre"])
        if el.name == "hr" or not el.find_parent(["blockquote", "pre"])
    ]
    tags = [el.name for el in root.find_all(["h1", "h2", "h3", "h4", "p", "blockquote", "hr", "pre"])
            if el.name == "hr" or not el.find_parent(["blockquote", "pre"])]
    fallback = "\n\n".join("* * *" if t == "hr" else b for t, b in zip(tags, blocks) if b or t == "hr")

    def headings(t: str) -> int:
        return sum(is_chapter_heading(l) for l in t.split("\n"))

    # Prefer the fallback when trafilatura lost much of the text or its chapter headings.
    if len(text) < 0.6 * len(fallback) or headings(text) < headings(fallback):
        text = fallback
    return clean_text(re.sub(r"\n(?!\n)", "\n\n", re.sub(r"\n{2,}", "\n\n", text)))


def page_title(html: str) -> str:
    soup = BeautifulSoup(html, "lxml")
    og = soup.find("meta", property="og:title")
    raw = (og.get("content") if og else None) or (soup.title.get_text() if soup.title else "") or ""
    raw = re.sub(r"^The Project Gutenberg eBook of\s*", "", " ".join(raw.split()), flags=re.I)
    return re.split(r"\s+[|–—]\s+|, by ", raw)[0].strip()


def find_chapter_links(html: str, base_url: str) -> list[tuple[str, str]]:
    """Ordered, de-duplicated (url, label) chapter links on an index page."""
    soup = BeautifulSoup(html, "lxml")
    host = urlparse(base_url).netloc
    here = urldefrag(base_url)[0]
    links: dict[str, str] = {}
    for a in soup.find_all("a", href=True):
        url = urldefrag(urljoin(base_url, a["href"]))[0]
        parts = urlparse(url)
        label = " ".join(a.get_text(" ", strip=True).split())
        if parts.scheme not in {"http", "https"} or parts.netloc != host or url == here:
            continue
        if re.fullmatch(r"(?:next|prev(?:ious)?|first|last|latest)\b.*", label, re.I):
            continue
        slug = parts.path.rstrip("/").rsplit("/", 1)[-1] + ("?" + parts.query if parts.query else "")
        if is_chapter_heading(label) or re.match(r"^\s*(?:ch(?:ap)?\.?\s*)?\d+\b", label) \
                or re.search(r"(?:chapter|chap|ch|episode)[._-]?\d+", slug, re.I) \
                or (_CHAPTER_LINK.match(label) and len(label) < 80):
            links.setdefault(url, label or slug)
    items = list(links.items())
    # Many serial sites list newest first.
    nums = [int(m.group()) for _, l in items if (m := re.search(r"\d+", l))]
    if len(nums) > 2 and all(a >= b for a, b in zip(nums, nums[1:])) and nums[0] > nums[-1]:
        items.reverse()
    return items


def load_url(
    url: str, mode: WebMode = "auto", max_chapters: int = 300, progress: Progress | None = None
) -> tuple[str, list[Chapter]]:
    """Return (title, chapters) for a web book."""
    fetcher = _Fetcher()
    html = fetcher.get(url)
    title = page_title(html) or urlparse(url).netloc
    text = extract_page_text(html)
    links = find_chapter_links(html, url) if mode != "single" else []
    if mode == "index" and not links:
        raise IngestionError("No chapter links were found on that page. Try single-page mode.")
    # A real single-page book is long; an index page is mostly links.
    use_index = mode == "index" or (mode == "auto" and len(links) >= 3 and len(text) < 20_000)
    if use_index:
        sections: list[tuple[str, str]] = []
        links = links[:max_chapters]
        for i, (link, label) in enumerate(links, 1):
            if progress:
                progress(i / len(links), f"Fetching {label[:60]} ({i}/{len(links)})")
            body = extract_page_text(fetcher.get(link))
            first, _, rest = body.partition("\n")
            if is_chapter_heading(first) and rest.strip():
                body = rest.strip()
            sections.append((label, body))
        chapters = number_chapters(sections)
    else:
        chapters = split_chapters(text)
    if sum(len(c.text) for c in chapters) < 500:
        raise IngestionError("Hardly any readable text was found. The page may need JavaScript or a login.")
    return title, chapters
