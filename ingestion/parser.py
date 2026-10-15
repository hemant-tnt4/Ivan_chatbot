import mistune
from typing import List, Any, Dict
from ingestion.schemas import ParsedNode


class MarkdownASTParser:
    """Structure-aware Markdown AST parser using mistune v3."""

    def __init__(self):
        self.markdown = mistune.create_markdown(renderer='ast', plugins=['table'])

    def parse(self, markdown_text: str) -> List[ParsedNode]:
        """Parses Markdown text into a sequence of structural AST nodes with heading lineage."""
        parsed_res = self.markdown.parse(markdown_text)
        if isinstance(parsed_res, tuple):
            ast_tokens = parsed_res[0]
        else:
            ast_tokens = parsed_res

        nodes: List[ParsedNode] = []
        heading_stack: List[Dict[str, Any]] = []

        for token in ast_tokens:
            if not isinstance(token, dict):
                continue
            token_type = token.get("type")

            if token_type == "heading":
                level = token.get("attrs", {}).get("level", 1)
                # Extract text from children which contains the actual heading content
                children = token.get("children", [])
                text_content = self._extract_text(children)
                text_content = text_content.strip()

                while heading_stack and heading_stack[-1]["level"] >= level:
                    heading_stack.pop()

                heading_stack.append({"level": level, "text": text_content})
                current_hierarchy = [h["text"] for h in heading_stack]

                nodes.append(ParsedNode(
                    node_type="heading",
                    level=level,
                    heading_text=text_content,
                    content=text_content,
                    heading_hierarchy=current_hierarchy
                ))

            elif token_type in ("paragraph", "block_code", "table", "list", "block_quote"):
                content = self._token_to_markdown(token).strip()
                if not content:
                    continue

                node_type_map = {
                    "paragraph": "paragraph",
                    "block_code": "code_block",
                    "table": "table",
                    "list": "list",
                    "block_quote": "blockquote"
                }

                current_hierarchy = [h["text"] for h in heading_stack]
                nodes.append(ParsedNode(
                    node_type=node_type_map.get(token_type, "paragraph"),
                    content=content,
                    heading_hierarchy=current_hierarchy
                ))

        return nodes

    def _extract_text(self, token: Any) -> str:
        """Extracts plain text from AST token or list of tokens."""
        if isinstance(token, str):
            return token
        if isinstance(token, list):
            return "".join(self._extract_text(child) for child in token)
        if isinstance(token, dict):
            if "text" in token:
                return str(token["text"])
            if token.get("type") in ("softbreak", "linebreak"):
                return "\n"
            if "raw" in token:
                return str(token["raw"])
            children = token.get("children", [])
            if isinstance(children, list):
                return "".join(self._extract_text(c) for c in children)
            elif isinstance(children, str):
                return children
        return ""

    def _render_inline(self, token: Any) -> str:
        """Renders inline AST tokens preserving links, bold, italics, code spans, and line breaks."""
        if isinstance(token, str):
            return token
        if isinstance(token, list):
            return "".join(self._render_inline(child) for child in token)
        if isinstance(token, dict):
            token_type = token.get("type")
            if token_type in ("softbreak", "linebreak"):
                return "\n"
            elif token_type == "link":
                url = token.get("attrs", {}).get("url", "")
                children = token.get("children", [])
                text = self._render_inline(children) if children else url
                return f"[{text}]({url})" if url else text
            elif token_type == "strong":
                text = self._render_inline(token.get("children", []))
                return f"**{text}**"
            elif token_type == "emphasis":
                text = self._render_inline(token.get("children", []))
                return f"*{text}*"
            elif token_type == "codespan":
                raw = token.get("raw", "") or self._extract_text(token)
                return f"`{raw}`"
            elif token_type == "image":
                url = token.get("attrs", {}).get("url", "")
                alt = token.get("attrs", {}).get("alt", "") or self._extract_text(token)
                return f"![{alt}]({url})" if url else ""
            elif token_type == "text":
                return str(token.get("raw") if "raw" in token else token.get("text", ""))

            children = token.get("children")
            if isinstance(children, list):
                return "".join(self._render_inline(c) for c in children)
            elif isinstance(children, str):
                return children

            if "text" in token:
                return str(token["text"])
            if "raw" in token:
                return str(token["raw"])
        return ""

    def _token_to_markdown(self, token: Dict[str, Any]) -> str:
        """Reconstructs Markdown text representation for a block token."""
        token_type = token.get("type")
        if token_type == "paragraph":
            children = token.get("children", [])
            return self._render_inline(children) if children else self._render_inline(token)
        elif token_type == "block_code":
            raw_code = token.get("raw", "") or self._extract_text(token)
            lang = token.get("attrs", {}).get("info", "") or ""
            return f"```{lang}\n{raw_code}\n```"
        elif token_type == "table":
            return self._render_table_token(token)
        elif token_type == "list":
            return self._render_list_token(token)
        elif token_type == "block_quote":
            children = token.get("children", [])
            content = self._render_inline(children) if children else self._extract_text(token)
            lines = [f"> {line}" for line in content.splitlines() if line.strip()]
            return "\n".join(lines)
        return self._render_inline(token)

    def _render_table_token(self, token: Dict[str, Any]) -> str:
        """Renders mistune table token to clean Markdown table text preserving inline links."""
        children = token.get("children", [])
        rows_text = []
        for child in children:
            if isinstance(child, dict) and child.get("type") in ("table_head", "table_body"):
                for row in child.get("children", []):
                    if isinstance(row, dict):
                        cells = [self._render_inline(cell.get("children", cell)).strip() for cell in row.get("children", [])]
                        rows_text.append("| " + " | ".join(cells) + " |")

        if len(rows_text) > 1:
            header_cell_count = len(rows_text[0].split("|")) - 2
            divider = "| " + " | ".join(["---"] * max(1, header_cell_count)) + " |"
            rows_text.insert(1, divider)

        return "\n".join(rows_text)

    def _render_list_token(self, token: Dict[str, Any]) -> str:
        """Renders list token to Markdown list text preserving inline links."""
        items = []
        is_ordered = token.get("attrs", {}).get("depth", 0) > 0 or token.get("attrs", {}).get("ordered", False)
        children = token.get("children", [])

        for idx, item in enumerate(children, start=1):
            if isinstance(item, dict):
                item_children = item.get("children", item)
                text = self._render_inline(item_children).strip()
                prefix = f"{idx}. " if is_ordered else "- "
                items.append(f"{prefix}{text}")

        return "\n".join(items)
