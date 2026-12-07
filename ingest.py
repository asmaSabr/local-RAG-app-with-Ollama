from pathlib import Path

from pypdf import PdfReader

WINDOW = 160   # nombre de mots par passage
OVERLAP = 32   # mots repris du passage précédent


def chunks(text, window=WINDOW, overlap=OVERLAP):
    """Découpe le texte d'une page en fenêtres de mots qui se chevauchent."""
    words = text.split()
    if not words:
        return []
    step = window - overlap          # on avance de 128 mots à chaque fois
    out, start = [], 0
    while True:
        out.append(" ".join(words[start:start + window]))
        if start + window >= len(words):   # la fenêtre atteint la fin de la page
            break
        start += step
    return out


def extract(path, max_pages=None):
    """Renvoie une liste de (nom_fichier, page, passage)."""
    path = Path(path)
    reader = PdfReader(str(path))
    if max_pages is not None and len(reader.pages) > max_pages:
        raise ValueError(f"Le PDF a {len(reader.pages)} pages (limite {max_pages}).")
    rows = []
    for page_number, page in enumerate(reader.pages, 1):    # pages numérotées à partir de 1
        for passage in chunks(page.extract_text() or ""):
            rows.append((path.name, page_number, passage))
    return rows


if __name__ == "__main__":
    import sys
    for f, p, t in extract(sys.argv[1])[:5]:
        print(f"{f} p.{p} ({len(t.split())} mots) : {t[:100]}...")