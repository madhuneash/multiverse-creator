"""Export a novel as Markdown or EPUB."""
from __future__ import annotations

import html
import io
import re
import uuid

import markdown
from ebooklib import epub

from src.models import MasterOutline

_CSS = """body{font-family:Georgia,serif;line-height:1.5;margin:5%}
h1{text-align:center;margin:2em 0 1.5em}p{margin:0;text-indent:1.4em}
h1+p,hr+p{text-indent:0}hr{border:0;text-align:center;margin:1.5em}hr:before{content:"* * *"}"""


def to_markdown(outline: MasterOutline, chapters: list[str]) -> str:
    return f"# {outline.title}\n\n" + "\n\n---\n\n".join(c.strip().replace("# ", "## ", 1) for c in chapters) + "\n"


def to_epub(outline: MasterOutline, chapters: list[str], author: str = "Multiverse Creator") -> bytes:
    book = epub.EpubBook()
    book.set_identifier(str(uuid.uuid4()))
    book.set_title(outline.title)
    book.set_language("en")
    book.add_author(author)
    css = epub.EpubItem(uid="style", file_name="style/book.css", media_type="text/css", content=_CSS.encode())
    book.add_item(css)
    items = []
    for i, text in enumerate(chapters, 1):
        heading, _, body = text.strip().partition("\n")
        title = heading.lstrip("# ").strip()
        body = re.sub(r"^\s*(?:[*#_\-]\s*){3,}$", "\n---\n", body, flags=re.M)
        page = epub.EpubHtml(title=title, file_name=f"chapter_{i:03d}.xhtml", lang="en")
        # Escape first: a stray "<" in prose must not become broken XHTML.
        page.content = f"<h1>{html.escape(title)}</h1>{markdown.markdown(html.escape(body, quote=False), output_format='xhtml')}"
        page.add_item(css)
        book.add_item(page)
        items.append(page)
    book.toc = items
    book.add_item(epub.EpubNcx())
    book.add_item(epub.EpubNav())
    book.spine = ["nav", *items]
    buf = io.BytesIO()
    epub.write_epub(buf, book)
    return buf.getvalue()
