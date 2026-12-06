"""Page-local review aids. Never supply these matches to the result writer."""
from collections import defaultdict
import re

from .measurements import box, norm
from .table_checks import NUM, join_words, merge_errors

FIGURE = re.compile(r"^(?:(?:supplementary|extended|supplemental)\s+)?fig(?:ure)?\.?\s*(?=\d|[a-z]\d|[ivxlcdm]+\b)", re.I)
NUMBER = re.compile(rf"[-+]?{NUM}(?:(?:%?±|\+/-|/){NUM})?%?")


def is_figure(name):
    return bool(FIGURE.match(name.strip()))


class ReviewIndex:
    def __init__(self, page):
        self.page = page
        self.matches = defaultdict(list)
        self.lines = []
        self.vectors = defaultdict(list)
        lines = []
        for word in sorted(page.extract_words(x_tolerance=1), key=lambda w: (w["bottom"], w["x0"])):
            if not lines or word["bottom"] - lines[-1][0]["bottom"] > 1.6:
                lines.append([])
            lines[-1].append(word)
        for pos, words in enumerate(lines):
            words = merge_errors(sorted(words, key=lambda w: w["x0"]))
            # Dual percentage tokens are review hints only. Preserve both units.
            merged = []
            for word in words:
                if (len(merged) >= 2 and merged[-1]["text"] == "±"
                        and all(re.fullmatch(NUM + "%", w["text"]) for w in (merged[-2], word))
                        and 0 <= merged[-1]["x0"] - merged[-2]["x1"] <= 5
                        and 0 <= word["x0"] - merged[-1]["x1"] <= 5):
                    parts = merged[-2:] + [word]
                    merged[-2:] = [join_words(parts, "".join(w["text"] for w in parts))]
                else:
                    merged.append(word)
            words = merged
            self.lines.append(words)
            numeric = [w for w in words if NUMBER.fullmatch(w["text"])]
            if len(numeric) >= 4:
                self.vectors[tuple(w["text"] for w in numeric)].append(pos)
            for w in numeric:
                self.matches[w["text"]].append((pos, w))

    def context(self, item):
        value = re.sub(r"\s*(±|\+/-|/)\s*", r"\1", item.printed_value.strip())
        figure = is_figure(item.table)
        result = {"review_only": True, "scope": "page", "kind": "figure" if figure else "table"}
        if not NUMBER.fullmatch(value):
            return dict(result, kind="non_scalar", source_kind=result["kind"])
        hits = self.matches.get(value, ())
        ranked = []
        for pos, w in hits:
            line = self.lines[pos]
            left = " ".join(a["text"] for a in line if a["x1"] <= w["x0"])
            match = bool(norm(item.model_row) and norm(item.model_row) in norm(left))
            ranked.append((not match, pos, w["x0"], w))
        options = []
        for mismatch, pos, _, w in sorted(ranked, key=lambda x: x[:3])[:8]:
            line = self.lines[pos]
            vector = tuple(a["text"] for a in line if NUMBER.fullmatch(a["text"]))
            nearby = []
            for prev in reversed(self.lines[max(0, pos-12):pos]):
                if w["top"] - prev[0]["bottom"] > 110:
                    break
                for a in prev:
                    if a["x0"] <= w["x1"]+3 and a["x1"] >= w["x0"]-3 and re.search(r"[a-zA-Z]", a["text"]):
                        nearby.append({"text": a["text"], "bbox": box(self.page, a)})
                if len(nearby) >= 4:
                    break
            options.append(dict(bbox=box(self.page, w), row_text=" ".join(a["text"] for a in line),
                                model_text_on_left=not mismatch, nearby_above=nearby[:4],
                                same_vector_other_rows=[box(self.page, self.lines[i][0])
                                                        for i in self.vectors.get(vector, ()) if i != pos][:8]))
        return dict(result, hit_count=len(hits), truncated=len(hits)>8, options=options)
