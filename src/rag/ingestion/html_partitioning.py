"""HTML partitioning utilities."""

import os

from unstructured.documents.elements import (
    ElementMetadata,
    ListItem,
    NarrativeText,
    Table,
    Text,
    Title,
)

from src.rag.ingestion.text_partitioning import _read_text_file
from src.utils.persian_normalizer import normalize_persian_text


def partition_html_file(filename: str):
    """Structure-preserving HTML parser independent of spaCy."""
    from lxml import html as lxml_html

    raw = _read_text_file(filename)
    root = lxml_html.fromstring(raw)
    for unwanted in root.xpath("//script|//style|//noscript|//template"):
        unwanted.drop_tree()

    elements = []
    base_name = os.path.basename(filename)

    def metadata():
        return ElementMetadata(filename=base_name, page_number=1)

    accepted = {"h1", "h2", "h3", "h4", "h5", "h6", "p", "li", "pre", "table"}
    for node in root.iter():
        tag = str(getattr(node, "tag", "")).lower()
        if tag not in accepted:
            continue
        ancestors = {
            str(getattr(parent, "tag", "")).lower() for parent in node.iterancestors()
        }
        if tag != "table" and "table" in ancestors:
            continue
        if tag == "p" and "li" in ancestors:
            continue

        if tag == "table":
            rows = [
                [
                    normalize_persian_text(" ".join(cell.itertext()))
                    for cell in row.xpath("./th|./td")
                ]
                for row in node.xpath(".//tr")
            ]
            rows = [row for row in rows if any(row)]
            if rows:
                text = "\n".join(" | ".join(row) for row in rows)
                elements.append(
                    Table(
                        text=text,
                        metadata=ElementMetadata(
                            filename=base_name,
                            page_number=1,
                            text_as_html=lxml_html.tostring(
                                node,
                                encoding="unicode",
                            ),
                        ),
                    )
                )
            continue

        text = normalize_persian_text(" ".join(node.itertext()))
        if not text:
            continue
        element_metadata = metadata()
        if tag.startswith("h"):
            element_class = Title
            element_metadata.heading_level = int(tag[1])
        elif tag == "li":
            element_class = ListItem
        else:
            element_class = Text if tag == "pre" else NarrativeText
        elements.append(element_class(text=text, metadata=element_metadata))
    from src.rag.ingestion.element_context import normalize_elements_context

    return normalize_elements_context(elements, filename)
