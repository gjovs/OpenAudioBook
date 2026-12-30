from pathlib import Path

import pymupdf

OUT = Path(__file__).resolve().parent.parent / "samples" / "sample_book_en.pdf"

PAGES = [
    (
        "Chapter 1: The Lighthouse of Saltwind",
        [
            "The lighthouse stood on a dark cliff above the restless sea, its white tower shining against the purple sky. "
            "Every evening, old Martin climbed the narrow stairs with a brass lamp in his hands and a song on his lips.",
            "He had kept the light burning for thirty years. Ships from distant ports knew the rhythm of its beam, "
            "and fishermen said that as long as the lamp turned, no storm could truly frighten them.",
            "One cold October night, a young girl named Clara arrived at the door with a wet notebook and an incredible story. "
            "She claimed she had heard the ocean singing in a language no one in the village understood.",
        ],
    ),
    (
        "Chapter 2: The Song Beneath the Waves",
        [
            "Martin listened quietly while Clara opened the notebook. Inside, she had drawn strange blue symbols, "
            "curved like waves and bright like stars reflected on water. Her eyes were full of wonder and fear.",
            "They walked down to the beach together. The tide was low, revealing caves that were hidden most of the year. "
            "From deep inside the largest cave came a melody, soft and warm, rising above the sound of the wind.",
            "Follow me, Clara whispered, holding his hand. The song is calling us home, and I think it remembers your name.",
        ],
    ),
    (
        "Chapter 3: The Map of Stars",
        [
            "By midnight they had sailed beyond the harbor lights. Above them the Milky Way stretched across the sky like a river of silver. "
            "Clara pointed to three bright stars and explained that the symbols in her notebook matched their positions.",
            "When the lighthouse beam swept across the horizon, the water beneath their small boat began to glow with golden circles. "
            "Martin laughed out loud, surprised by his own joy, and for the first time in many years he felt completely free.",
        ],
    ),
    (
        "Nota em Português (já em pt-BR — teste de detecção automática)",
        [
            "Este parágrafo já está escrito em português do Brasil. Ele serve para comprovar que o modo automático identifica o idioma "
            "e não traduz novamente o que já está em português.",
            "Com o sol nascendo sobre a baía, os pescadores voltavam para casa cantando músicas antigas. O café quente esperava por eles "
            "nas pequenas padarias do porto, e o cheiro de pão fresco tomava as ruas de pedra.",
        ],
    ),
]


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open()
    for title, paras in PAGES:
        page = doc.new_page(width=595, height=842)
        y = 72
        page.insert_text((72, y), title, fontsize=15, fontname="helv")
        y += 28
        for p in paras:
            words = p.split()
            lines = []
            cur = ""
            for w in words:
                if len(cur) + len(w) + 1 > 78:
                    lines.append(cur)
                    cur = w
                else:
                    cur = (cur + " " + w).strip()
            if cur:
                lines.append(cur)
            for ln in lines:
                page.insert_text((72, y), ln, fontsize=11, fontname="helv")
                y += 16
            y += 12
    doc.save(str(OUT))
    doc.close()
    print(f"Sample PDF written: {OUT} ({OUT.stat().st_size} bytes, {len(PAGES)} pages)")


if __name__ == "__main__":
    main()
