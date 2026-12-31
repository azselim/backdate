"""A scratch notebook that survives context resets."""

from __future__ import annotations

from . import Session, Tool, params


def save_note(s: Session, title: str, content: str) -> str:
    s.notes = [n for n in s.notes if n["title"] != title] + [{"title": title, "content": content}]
    (s.workdir / "notes.md").write_text(render(s))
    return f"Saved. The notebook has {len(s.notes)} note(s)."


def read_notes(s: Session) -> str:
    return render(s) or "The notebook is empty."


def render(s: Session) -> str:
    return "\n\n".join(f"## {n['title']}\n{n['content']}" for n in s.notes)


TOOLS = [
    Tool("save_note",
         "Save a note to your research notebook: findings, sources, candidate ideas, open questions. Saving with an "
         "existing title replaces that note.",
         params(["title", "content"], title={"type": "string", "minLength": 1}, content={"type": "string", "minLength": 1}),
         save_note),
    Tool("read_notes", "Read back everything in your research notebook.", params(), read_notes),
]
