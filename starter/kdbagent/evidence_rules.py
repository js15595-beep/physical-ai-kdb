"""Conservative, paper-scoped checks applied before evidence is written."""
import re
from collections import defaultdict

from pypdf import PdfReader


def named(text, name):
    return re.search(r"(?<!\w)" + re.escape(name) + r"(?!\w)", text, re.I)


MODEL = re.compile(r"\b(model|policy|network|transformer|autoencoder|classifier|trained|pretrained|fine-tuned|learning approach|language embeddings)\b", re.I)
COMPONENT = re.compile(r"\b(physics engine|simulator|simulation engine|software library|rendering engine)\b", re.I)


def model_supported(fact):
    mention = named(fact.quote, fact.entity)
    if not mention:
        return False
    after = fact.quote[mention.end():].lstrip(" ,")
    if COMPONENT.search(fact.entity) or re.match(
        r"(?:(?:is|was)\s+)?(?:(?:a|an|the)\s+)?(?:physics engine|simulator|simulation engine|software library|rendering engine)\b",
        after, re.I,
    ):
        return False
    # Require a role adjacent to the name, a training predicate, or an explicit
    # definition. A distant mention of a policy in the sentence is insufficient.
    if MODEL.search(fact.entity) or re.search(r"learning\s*\([^)]+\)$", fact.entity, re.I):
        return True
    before = fact.quote[:mention.start()]
    return bool(
        re.match(r"(?:(?:is|was|are|were)\s+)?(?:pretrained|trained|fine-tuned|distills)\b", after, re.I)
        or re.match(r"(?:(?:is|was)\s+)?(?:an?\s+)?(?:[\w-]+[, ]+){0,4}(?:model|policy|network|classifier|transformer)\b", after, re.I)
        or re.search(r"(?:model|policy|network|trained|pretrained|fine-tuned)\s+$", before, re.I)
        or re.search(r"embeddings extracted from\s+$", before, re.I)
        or re.search(r"learning\s*\($", before, re.I) and after.startswith(")")
    )


def model_aliases(facts, verified):
    families = defaultdict(set)
    for fact in facts:
        if fact.kind != "model" or not model_supported(fact):
            continue
        mention = named(fact.quote, fact.entity)
        full_form = re.fullmatch(r"(.+?)\s*\(([A-Z][A-Z0-9-]{1,12})\)", fact.entity)
        following = re.match(r"\s*\(([A-Z][A-Z0-9-]{1,12})\)", fact.quote[mention.end():])
        if full_form:
            full, short = full_form.groups()
        elif following:
            full, short = fact.entity, following[1]
        else:
            continue
        initials = "".join(word[0] for word in re.findall(r"[A-Za-z0-9]+", full))
        if initials.casefold() == short.replace("-", "").casefold() and verified(fact):
            families[short].add(full.casefold())
    out = {}
    for short, expansions in families.items():
        if len(expansions) == 1:
            full, = expansions
            for spelling in (full, short, f"{full} ({short})"):
                out[spelling.casefold()] = short
    return out


TELEOP = r"\bteleoperat\w*"
PATTERNS = {
    "human-collected": TELEOP + r"|\b(?:human|expert|operator)\w*[- ]+(?:collect\w*|demonstrat\w*)",
    "teleoperation": TELEOP,
    "pooled": r"\bpool(?:s|ed|ing)?\b",
    "scripted-policy": r"\bscripted polic\w*",
    "programmatically-generated": r"\b(?:programmatically|procedurally) generated\b",
    "simulated": r"\b(simulated|synthetic) (?:data|demonstrations|trajectories|episodes)\b",
}


def collection_supported(name, method, sentence):
    mention = named(sentence, name)
    if not mention:
        return False
    # Restrict lexical evidence to the named dataset and its own predicate.
    predicate = sentence[mention.end():].strip()
    if not re.match(r"^(?:dataset\s+)?(?:was|is|were|are|contains?|includes?|consists?|comprises?|pools?|combines?|aggregates?|uses?|provides?|has|collected|was collected)\b", predicate, re.I):
        return False
    sentence = re.split(r";|\b(?:whereas|while|but|unlike)\b", predicate, maxsplit=1, flags=re.I)[0]
    if re.search(r"\b(?:no|not|never|without)\b", sentence, re.I):
        return False
    slug = method.rsplit("/", 1)[-1]
    if slug == "simulated-teleoperation":
        return bool(re.search(TELEOP, sentence, re.I) and re.search(r"\bsimulat\w+", sentence, re.I))
    if slug == "cross-embodiment-pooling":
        return bool(re.search(PATTERNS["pooled"], sentence, re.I) and re.search(r"multiple robots|across embodiments|cross.embodiment", sentence, re.I))
    return bool(slug in PATTERNS and re.search(PATTERNS[slug], sentence, re.I))


def supported_performance(fact, sentences, verified):
    """Require a measured success claim and independent training evidence on this page."""
    if COMPONENT.search(fact.entity):
        return False
    subject = re.escape(fact.entity)
    claim = re.match(
        rf"^\s*{subject}\s+(?:reaches|achieves|attains|obtains)\s+"
        r"(\d+(?:\.\d+)?)\s*(?:percent\b|%)\s+success(?:\s+rate)?\s+on\s+\S+",
        fact.quote, re.I,
    )
    if not claim or float(claim[1]) > 100 or not verified(fact):
        return False
    for page, sentence in sentences:
        if page == fact.page and re.match(
            rf"^{subject}\s+(?:is|was)\s+(?:pretrained|trained|fine-tuned)\s+(?:on|with|using)\s+\S+",
            sentence, re.I,
        ):
            if verified(fact.model_copy(update={"quote": sentence, "sentence": sentence})):
                return True
    return False


def supported_facts(pdf, facts, pages, verified):
    """A replacement quote must name the dataset and be uniquely locatable."""
    page_sentences = None
    def sentences():
        nonlocal page_sentences
        if page_sentences is None:
            reader = PdfReader(pdf)
            page_sentences = []
            for page in sorted(pages):
                raw = reader.pages[page - 1].extract_text() or ""
                text = " ".join(raw.split())
                if re.search(r"(?im)^\s*(?:references|bibliography)\s*$", raw):
                    continue
                for sentence in re.split(r"(?<=[.!?])\s+", text):
                    page_sentences.append((page, sentence))
        return page_sentences

    for fact in facts:
        if fact.kind == "model" and not model_supported(fact):
            if supported_performance(fact, sentences(), verified):
                yield fact
                continue
            print(f"Deferred model on page {fact.page}: quote does not establish {fact.entity!r} as a model")
            continue
        if fact.kind != "dataset" or not fact.collection:
            yield fact
            continue
        for method in fact.collection:
            if collection_supported(fact.entity, method, fact.quote):
                yield fact.model_copy(update={"collection": [method]})
                continue
            for page, sentence in sentences():
                if collection_supported(fact.entity, method, sentence):
                    replacement = fact.model_copy(update=dict(page=page, quote=sentence, sentence=sentence, collection=[method]))
                    if verified(replacement):
                        yield replacement
                        break
            else:
                print(f"Deferred collection for {fact.entity}: no verified sentence for {method}")
