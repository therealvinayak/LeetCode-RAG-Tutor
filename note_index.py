"""Incremental local search over Markdown problem sections."""
import hashlib
import re
import sqlite3
from contextlib import closing
from pathlib import Path

PROBLEM = re.compile(r"https?://(?:www\.)?leetcode\.com/problems/([\w-]+)", re.I)
HEADING = re.compile(r"^#{1,6}\s+(.+)")
STOP = set("a an the my in of how do i is to at for with and or can you this it me given return".split())


def sections(content, fallback):
    title, lines, fence = fallback, [], ""
    for line in content.splitlines():
        marker = re.match(r"^\s*(`{3,}|~{3,})", line)
        heading = HEADING.match(line) if not fence else None
        if marker:
            token = marker[1]
            if not fence:
                fence = token
            elif token.startswith(fence) and line.strip() == token:
                fence = ""
        problem = PROBLEM.search(line) if heading else None
        if problem or (heading and line.startswith("# ")):
            if lines and any(x.strip() for x in lines[1:]):
                yield title, "\n".join(lines)
            title = problem[1].replace("-", " ") if problem else heading[1]
            lines = []
        lines.append(line)
    if any(x.strip() for x in lines):
        yield title, "\n".join(lines)


class NoteIndex:
    def __init__(self, folder, database):
        self.folder = Path(folder)
        self.database = database

    def sync(self):
        self.folder.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.database, timeout=30)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("CREATE TABLE IF NOT EXISTS files(path TEXT PRIMARY KEY, digest TEXT)")
            db.execute("CREATE VIRTUAL TABLE IF NOT EXISTS notes USING fts5(title, body, source UNINDEXED)")
            previous = dict(db.execute("SELECT path,digest FROM files"))
            seen = set()
            for file in sorted(self.folder.rglob("*")):
                if not file.is_file() or file.suffix.lower() != ".md":
                    continue
                source = file.relative_to(self.folder).as_posix()
                seen.add(source)
                data = file.read_bytes()
                digest = hashlib.sha256(data).hexdigest()
                if previous.get(source) == digest:
                    continue
                db.execute("DELETE FROM notes WHERE source=?", (source,))
                for title, body in sections(data.decode("utf-8-sig"), file.stem):
                    db.execute("INSERT INTO notes VALUES(?,?,?)", (title, body, source))
                db.execute("INSERT OR REPLACE INTO files VALUES(?,?)", (source, digest))
            for source in previous.keys() - seen:
                db.execute("DELETE FROM files WHERE path=?", (source,))
                db.execute("DELETE FROM notes WHERE source=?", (source,))
            return {"files": len(seen), "sections": db.execute("SELECT count(*) FROM notes").fetchone()[0]}

    def search(self, query):
        url = PROBLEM.search(query)
        words = re.findall(r"[a-z0-9]+", (url[1] if url else query).lower())
        terms = list(dict.fromkeys(w for w in words if w not in STOP))[:50]
        if not terms:
            return []
        match = " OR ".join(f'"{w}"' for w in terms)
        with closing(sqlite3.connect(self.database)) as db:
            rows = db.execute("SELECT title,source,body FROM notes WHERE notes MATCH ? "
                              "ORDER BY bm25(notes,8,1,0) LIMIT 4", (match,))
            return [dict(title=t, source=s, excerpt=b[:10000]) for t, s, b in rows]
