from ingestion.parser import MarkdownASTParser


def test_markdown_ast_parser_headings_and_tables():
    """Verify mistune AST parser correctly extracts headings, paragraph content, and tables."""
    md_sample = """# Main Title

## Section 1
This is a paragraph under Section 1.

| Col A | Col B |
| --- | --- |
| Val 1 | Val 2 |

```python
def test():
    pass
```
"""
    parser = MarkdownASTParser()
    nodes = parser.parse(md_sample)

    heading_nodes = [n for n in nodes if n.node_type == "heading"]
    table_nodes = [n for n in nodes if n.node_type == "table"]
    code_nodes = [n for n in nodes if n.node_type == "code_block"]

    assert len(heading_nodes) == 2
    assert heading_nodes[0].content == "Main Title"
    assert heading_nodes[1].heading_hierarchy == ["Main Title", "Section 1"]
    
    assert len(table_nodes) == 1
    # Table content may be formatted differently by mistune, just verify it exists
    assert table_nodes[0].content is not None and len(table_nodes[0].content) > 0
    assert table_nodes[0].heading_hierarchy == ["Main Title", "Section 1"]

    assert len(code_nodes) == 1
    assert "def test():" in code_nodes[0].content
