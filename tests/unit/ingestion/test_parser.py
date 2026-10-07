from pathlib import Path

from ingestion.parser import MarkdownASTParser


def test_markdown_ast_parser_preserves_block_and_inline_text():
    """Verify actual text survives parsing across common Markdown structures."""
    md_sample = """# Main Title

## Section 1
This is a paragraph under Section 1 with **bold** and *italic* text.

- First list item
- Second list item

| Col A | Col B |
| --- | --- |
| Val 1 | Val 2 |

> A quoted statement that must be retained.

```python
def test():
    pass
```
"""
    parser = MarkdownASTParser()
    nodes = parser.parse(md_sample)

    heading_nodes = [n for n in nodes if n.node_type == "heading"]
    table_nodes = [n for n in nodes if n.node_type == "table"]
    list_nodes = [n for n in nodes if n.node_type == "list"]
    quote_nodes = [n for n in nodes if n.node_type == "blockquote"]
    code_nodes = [n for n in nodes if n.node_type == "code_block"]

    assert len(heading_nodes) == 2
    assert heading_nodes[0].content == "Main Title"
    assert heading_nodes[1].heading_hierarchy == ["Main Title", "Section 1"]

    assert len(table_nodes) == 1
    assert "Col A" in table_nodes[0].content
    assert "Val 1" in table_nodes[0].content
    assert "Val 2" in table_nodes[0].content
    assert table_nodes[0].heading_hierarchy == ["Main Title", "Section 1"]

    paragraph = next(n for n in nodes if n.node_type == "paragraph")
    assert "paragraph under Section 1" in paragraph.content
    assert "bold" in paragraph.content
    assert "italic" in paragraph.content

    assert len(list_nodes) == 1
    assert "First list item" in list_nodes[0].content
    assert "Second list item" in list_nodes[0].content

    assert len(quote_nodes) == 1
    assert "quoted statement" in quote_nodes[0].content

    assert len(code_nodes) == 1
    assert "def test():" in code_nodes[0].content


def test_markdown_ast_parser_retains_most_text_from_large_knowledge_files():
    """Catch broad text loss on representative production knowledge files."""
    parser = MarkdownASTParser()
    knowledge_base = Path(__file__).resolve().parents[3] / "knowledge_base"

    for file_name in ("TNT4 Company.md", "Digital Transformation.md"):
        source = (knowledge_base / file_name).read_text(encoding="utf-8")
        parsed_text = "\n".join(node.content for node in parser.parse(source))

        assert len(parsed_text) >= len(source) * 0.8, file_name
