"""Split the bibliography using PDF reading order, retaining mixed pages."""
import re

REF = re.compile(r"(?im)^[ \t]*(?:references|bibliography)[ \t]*$")
EXPLICIT = re.compile(r"(?im)^[ \t]*(?:appendices|supplementary (?:material|information)|appendix(?:[ \t]+[a-z0-9]+|[a-z])?(?:[ \t]*[:\-][ \t]+[^\n]{2,85})?)[ \t]*$")
LETTER = re.compile(r"(?m)^[ \t]*([A-Z])(\.?)[ \t]+([A-Z][^,\n;@]{1,85})[ \t]*$")
CITATION = re.compile(r"(?m)^\s*\[\d+\]|\b(?:19|20)\d\d[a-z]?\b|doi:|arXiv:|https?://",re.I)
TOPIC = re.compile(r"(?i)\b(?:contributions|datasets?|details|experiments?|results|analysis|proofs?|ablations?|evaluation|implementation|examples?|statistics|tasks?|methods?|algorithms?|supplementary|additional)\b")

def heading(tail):
    for match in LETTER.finditer(tail):
        letter,dot,title=match.groups()
        if title.endswith(".") or CITATION.search(title) or re.search(r"\b[A-Z]\.",title):
            continue
        if not TOPIC.search(title) and not re.search(r"(?m)^[ \t]*"+chr(ord(letter)+1)+r"\.?[ \t]+[A-Z][^,;\n]{2,70}$",tail[match.end():]):
            continue
        if letter!="A" and not TOPIC.search(title):
            continue
        return match.start()

def reference_cuts(pages):
    cuts={}
    inside=False
    for i,t in enumerate(pages):
        start=0
        prefix=""
        if not inside:
            m=REF.search(t)
            if not m:
                continue
            inside=True
            prefix=t[:m.start()]
            start=m.end()
        tail=t[start:]
        explicit=EXPLICIT.search(tail)
        end=explicit.start() if explicit else heading(tail)
        if end is None:
            cuts[i]=prefix
            continue
        # Preserve leading figures before a heading, but not reference entries.
        before=tail[:end]
        if not start and not CITATION.search(before) and re.search(r"(?im)^(?:fig(?:ure)?\.?|table)\s*\d+",before):
            end=0
        cuts[i]=prefix+"\n"+tail[end:]
        inside=False
    return cuts
