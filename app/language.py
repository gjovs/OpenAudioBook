import re

PT_STOPWORDS = {
    "o", "a", "os", "as", "um", "uma", "de", "do", "da", "dos", "das", "em", "no",
    "na", "nos", "nas", "que", "e", "é", "não", "para", "com", "por", "mais", "como",
    "mas", "foi", "são", "está", "estão", "muito", "também", "seu", "sua", "isso",
    "ele", "ela", "eles", "nós", "você", "vocês", "um", "pelo", "pela", "já", "ao",
}

EN_STOPWORDS = {
    "the", "a", "an", "of", "and", "to", "in", "is", "are", "was", "were", "that",
    "it", "for", "with", "as", "his", "her", "he", "she", "you", "your", "they",
    "this", "be", "by", "on", "at", "from", "or", "have", "has", "had", "not", "but",
    "which", "would", "there", "their", "will", "can", "could", "said", "all",
}


def language_scores(text: str) -> tuple[float, float]:
    words = re.findall(r"[a-záàâãéêíóôõúç]+", text.lower())
    if not words:
        return 0.0, 0.0
    pt_hits = sum(1 for w in words if w in PT_STOPWORDS)
    en_hits = sum(1 for w in words if w in EN_STOPWORDS)
    return pt_hits / len(words), en_hits / len(words)


def is_portuguese(text: str) -> bool:
    pt_score, en_score = language_scores(text)
    words = re.findall(r"[a-záàâãéêíóôõúç]+", text.lower())
    pt_hits = sum(1 for w in words if w in PT_STOPWORDS)
    has_pt_specific = bool(re.search(r"[ãõ]|\bnão\b|\bvocê\b|\bcoração\b|\bentão\b", text.lower()))
    if pt_hits >= 2 and pt_score >= 0.12 and pt_score >= en_score * 0.85:
        return True
    if has_pt_specific and en_score < 0.18:
        return True
    return False


def needs_translation(text: str, mode: str) -> bool:
    if mode == "pt":
        return False
    if mode == "en":
        return True
    return not is_portuguese(text)
