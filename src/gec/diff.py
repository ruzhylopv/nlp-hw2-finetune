import unicodedata
from difflib import SequenceMatcher

from gec.metric import TOKEN


def inline_diff(source: str, revised: str, context: int | None = None) -> str:
    """Mark word-level changes inline: [-removed-] {+added+}.

    With `context`, unchanged runs keep only that many words on each side of an edit.
    """
    a, b = source.split(), revised.split()
    out = []
    for op, i1, i2, j1, j2 in SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if op != "equal":
            if i2 > i1: out.append("[-" + " ".join(a[i1:i2]) + "-]")
            if j2 > j1: out.append("{+" + " ".join(b[j1:j2]) + "+}")
        elif context is None or i2 - i1 <= 2 * context:
            out += a[i1:i2]
        else:
            # Keep the words next to the neighbouring edits; drop the edges of the text.
            before = a[i1:i1 + context] if i1 > 0 else []
            after = a[i2 - context:i2] if i2 < len(a) else []
            out += [*before, "...", *after]
    return " ".join(out)

# all kinds of dashes, minuses, ones in chinese :)
DASHES = "-‐‑‒–—―−"


def label_dashes(word: str) -> str:
    """Add the code point after each dash that is not inside a word: '—' -> '—(U+2014)'."""
    out = ""
    for k, char in enumerate(word):
        out += char
        inside = 0 < k < len(word) - 1 and word[k - 1].isalnum() and word[k + 1].isalnum()
        if char in DASHES and not inside:
            out += f"(U+{ord(char):04X})"
    return out


def _marked_words(source_words: list[str], revised_words: list[str]) -> list[str]:
    """The inline diff split by source word: item i shows what became of word i.

    Edits are attached to the first source word they touch; the extra last item
    holds insertions at the very end.
    """
    parts = [[] for _ in range(len(source_words) + 1)]
    matcher = SequenceMatcher(None, source_words, revised_words, autojunk=False)
    for op, i1, i2, j1, j2 in matcher.get_opcodes():
        if op == "equal":
            for i in range(i1, i2):
                parts[i].append(source_words[i])
            continue
        if i2 > i1: parts[i1].append("[-" + " ".join(source_words[i1:i2]) + "-]")
        if j2 > j1: parts[i1].append("{+" + " ".join(revised_words[j1:j2]) + "+}")
    return [" ".join(p) for p in parts]


def compare(source: str, reference: str, prediction: str, context: int = 3) -> str:
    """
    Reference and prediction diffs over the same source snippets, one above the other.
    Made for EDA or error analysis.

    Example:

    === uk_73f99a00d154dc097607005c78671460
    reference:  у руці свою всохлу маленьку руку, ніби
    prediction: у руці свою [-всохлу-] {+висохлу+} маленьку руку, ніби

    reference:  ніколи не відчував, [--(U+002D)-] {+—(U+2014)+} скажи мені, чи
    prediction: ніколи не відчував, -(U+002D) скажи мені, чи

    ...
    """
    label_dashes_sent = lambda sentence: [label_dashes(word) for word in sentence.split()]

    words = label_dashes_sent(source)
    ref = _marked_words(words, label_dashes_sent(reference))
    pred = _marked_words(words, label_dashes_sent(prediction))
    words.append("")

    changed = [i for i, word in enumerate(words) if ref[i] != word or pred[i] != word]
    shown = {j for i in changed for j in range(i - context, i + context + 1) if 0 <= j < len(words)}

    return "\n\n".join(
        f"reference:  {_join(ref, snippet)}\nprediction: {_join(pred, snippet)}"
        for snippet in _consecutive_runs(shown)
    )




def _join(parts: list[str], snippet: list[int]) -> str:
    """Join the parts at the snippet positions, skipping empty ones."""
    return " ".join(parts[i] for i in snippet if parts[i])


def _consecutive_runs(positions: set[int]) -> list[list[int]]:
    """Group positions into runs of consecutive numbers: {1, 2, 5} -> [[1, 2], [5]]."""
    runs = []
    for i in sorted(positions):
        if runs and i == runs[-1][-1] + 1:
            runs[-1].append(i)
        else:
            runs.append([i])
    return runs


def edit_spans(a: str, b: str) -> list[tuple]:
    """Character spans of the edits between two texts: [((start, end) in a, (start, end) in b), ...].
    """
    a_tokens, b_tokens = list(TOKEN.finditer(a)), list(TOKEN.finditer(b))
    a_words, b_words = ([unicodedata.normalize("NFC", t.group()) for t in tokens] for tokens in (a_tokens, b_tokens))

    def to_chars(tokens, text, start, end):
        first = tokens[start].start() if start < len(tokens) else len(text)
        return first, tokens[end - 1].end() if end > start else first

    return [
        (to_chars(a_tokens, a, i1, i2), to_chars(b_tokens, b, j1, j2))
        for op, i1, i2, j1, j2 in SequenceMatcher(None, a_words, b_words, autojunk=False).get_opcodes()
        if op != "equal"
    ]
