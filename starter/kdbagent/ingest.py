"""ingest <pdf>: read one paper and add what it says to your lake.

What the starter does: it registers the PDF in the lake's media table with the RegisterMedia
action, so every row can cite it by its sha256. Then it reads the paper a few pages at a time with
the extraction agent from kdb-tools, whose output is your typed facts. Every fact is a
kdb_tools.agent.Quote, so the agent sends back any quote that is not on the page it names. Last,
it checks the rows you wrote with okf-validate and okf-ground.

What is yours: better instructions, how pages are chunked, table cells, ontology terms, aliases,
contested claims, and write_rows, which turns the facts into rows of the VLA tables.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import re
from pypdf import PdfReader

from urllib.parse import quote

from .evidence_rules import model_aliases, supported_facts
from .page_cache import PageExtractor
from .table_result_io import process_tables
from kdb_tools import guard
from kdb_tools.actions import Context
from kdb_tools.actions.objects import RegisterMedia, UpsertObjects
from kdb_tools.annotate import highlight
from kdb_tools.seed import already_highlighted
from kdb_tools.agent import Chunk, Quote, extraction_agent, pdf_chunks
from kdb_tools.media import sha256_of
from kdb_tools.tools import Checked, KdbTools
from pydantic import BaseModel, Field, model_validator
from pydantic_ai import Agent

import pdfplumber


CollectionMethod = Literal[
    "https://kdb.aegean.ai/datasets/collection/human-collected",
    "https://kdb.aegean.ai/datasets/collection/pooled",
    "https://kdb.aegean.ai/datasets/collection/programmatically-generated",
    "https://kdb.aegean.ai/datasets/collection/simulated",
    "https://kdb.aegean.ai/vla-datasets/collection/cross-embodiment-pooling",
    "https://kdb.aegean.ai/vla-datasets/collection/scripted-policy",
    "https://kdb.aegean.ai/vla-datasets/collection/simulated-teleoperation",
    "https://kdb.aegean.ai/vla-datasets/collection/teleoperation",
]


class Fact(Quote):
    entity: str = Field(
        description="The model, dataset or benchmark named in the paper."
    )
    kind: Literal["model", "dataset", "benchmark"]
    sentence: str = Field(
        description="One sentence in your own words supported by the quote."
    )
    collection: list[CollectionMethod] = Field(
        default_factory=list,
        description=(
            "For a dataset, choose only collection methods directly supported "
            "by this fact's exact quote. If the quote only says a model used "
            "the dataset, leave this list empty. For models and benchmarks, "
            "also leave it empty."
        ),
    )

TrainingRole = Literal[
    "https://kdb.aegean.ai/datasets/roles/pretraining",
    "https://kdb.aegean.ai/datasets/roles/fine-tuning",
    "https://kdb.aegean.ai/datasets/roles/co-training",
    "https://kdb.aegean.ai/vla-datasets/roles/cross-embodiment-pretraining",
    "https://kdb.aegean.ai/vla-datasets/roles/lora-fine-tuning",
    "https://kdb.aegean.ai/vla-datasets/roles/web-data-co-fine-tuning",
]


class TrainingFact(Quote):
    model: str = Field(description="Name of the model that was trained.")
    dataset: str = Field(description="Name or alias of the dataset used.")
    role: TrainingRole = Field(
        description="Training role directly supported by the quoted sentence."
    )

class TableResult(BaseModel):
    page: int = Field(ge=1, description="PDF page number, counted from 1.")
    table: str = Field(description="Printed table identifier, such as Table I.")
    model_row: str = Field(description="Model or variant named by the row header.")
    evaluation_column: str = Field(description="For grouped tables use row group / parent column / leaf column, omitting absent levels. Copy exact printed labels including qualifiers. Never omit the group for repeated rows.")
    printed_value: str = Field(description="Copy the entire cell verbatim, including units and any mean ± error. Never choose one side of a slash.")
    metric: str = Field(description="Metric measured, using the paper's wording.")
    trials: int | None = Field(
        default=None,
        description="Number of evaluation trials for this cell, if explicitly stated.",
    )

    trials_quote: str | None = Field(
        default=None,
        description="Exact text supporting the trial count, if stated.",
    )

    @model_validator(mode="after")
    def require_trial_evidence(self):
        if self.trials is not None and not (self.trials_quote or "").strip():
            raise ValueError(
                "Copy the exact sentence supporting trials from this table's "
                "caption or text. If the trial count is unreported, "
                "leave both fields null."
            )
        return self

class ChunkFacts(BaseModel):
    table_results: list[TableResult] = Field(
        default_factory=list,
        description=(
            "Extract experimental results from tables on the supplied pages. "
            "Return a separate item for each unambiguous model-row and "
            "evaluation-column intersection. Keep each column's own value. "
            "Use the caption to identify the metric and evaluation trial count. "
            "For repeated subcolumns use the printed legend in order, including the parent, stage and variant. "
            "Do not flatten multiple configurations or assign cross-model statistics to one model. "
            "Skip training hyperparameters, parameter counts and architecture flags. "
            "Training demonstrations and evaluation trials are different quantities. "
            "Leave the list empty when there is no supported table result."
        ),
    )

    facts: list[Fact] = Field(default_factory=list)
    trained_on: list[TrainingFact] = Field(
        default_factory=list,
        description=(
            "Model-dataset training relationships directly supported by this "
            "page. Include a relationship only if the evidence identifies "
            "the model, dataset and training role. Otherwise leave it out."
        ),
    )


INSTRUCTIONS = (
    "Read the supplied pages of a research paper. Inspect each page for both "
    "entity facts and model-dataset training relationships.\n\n"

    "Include explicit corrections and challenges to earlier model or dataset claims. "
    "Keep the correction and its scope in a verbatim quote. "
    "For facts: extract named models, datasets, and benchmarks when the paper "
    "makes a substantive claim about them. Skip bibliography entries and "
    "citation titles. An architecture component such as an action head or "
    "encoder is a separate model only if the paper explicitly presents it "
    "as one.\n\n"

    "For trained_on: whenever a sentence identifies a model, its training "
    "dataset, and a supported training role, add a trained_on item. A sentence "
    "saying a model was pretrained on a named dataset supports the pretraining "
    "role. Include the relationship even if you also return an entity fact "
    "from the same sentence. If the sentence only describes evaluation, or "
    "does not establish the training role, leave that relationship out.\n\n"

    "For every item, copy one complete supporting sentence exactly from the "
    "specified PDF page. Use the names or aliases actually used by the paper."
)


@dataclass
class Paper:
    """The paper being ingested, as the lake knows it."""

    pdf: Path
    sha256: str  # its key in kdb.media; every MediaRef that cites the paper names it

    @property
    def arxiv_id(self) -> str:
        return self.pdf.stem  # the library keeps each paper as papers/<arxiv-id>.pdf


@dataclass
class Ingested:
    paper: Paper
    facts: list[Fact]
    rows: list[str]  # what write_rows wrote, each as <table>/<iri>
    checked: Checked = field(default_factory=Checked)  # okf-validate and okf-ground on those rows only


def make_agent(model, root: Path | None = None, settings: dict | None = None) -> Agent[Chunk, ChunkFacts]:
    """The chunk agent. Given the kDB root, it can also call find_quote, find_value, find_cell and check_pages
    from kdb-tools, so it can look a quote up before it answers instead of being sent back."""
    return extraction_agent(model, ChunkFacts, INSTRUCTIONS, root=root, settings=settings)


def make_page_agent(model, root, pdf, settings, model_id):
    instructions = INSTRUCTIONS + (
        "\nWork from this PDF page. Return the structured output directly. "
        "Copy supporting quotes verbatim. Omit claims without supporting evidence."
    )
    agent = extraction_agent(model, ChunkFacts, instructions, root=None, settings=settings)
    cache = root.parent / "batch_runs" / pdf.stem / sha256_of(pdf.read_bytes()) / "paged_v1"
    identity = [str(model_id), agent.model.model_name, settings, instructions, ChunkFacts.model_json_schema()]
    return PageExtractor(agent, ChunkFacts, cache, identity)


def per_domain_trials(lines, table):
    """Recognize an explicit per-domain trial count in a contiguous table caption."""
    label = table.split()[-1]
    heading = re.compile(rf"^table\s+{re.escape(label)}\s*[:.]", re.I)
    starts = [i for i, line in enumerate(lines) if heading.match(line["text"])]
    if len(starts) != 1:
        return None

    first = lines[starts[0]]
    parts = [first["text"]]
    bottom = first["bottom"]
    for line in lines[starts[0] + 1:]:
        if line["top"] - bottom > 6 or re.match(r"^(table|fig(?:ure)?\.?)\s", line["text"], re.I):
            break
        if not re.search(r"\w", line["text"]):
            continue
        if abs(line["x0"] - first["x0"]) > 5:
            break
        parts.append(line["text"])
        bottom = line["bottom"]

    caption = " ".join(parts)
    matches = list(re.finditer(
        r"\b(?:in|for) each domain,\s+success rates are averaged over (\d+) trials\.",
        caption, re.I,
    ))
    if len(matches) == 1:
        return int(matches[0][1]), matches[0][0]
    return None


def local_trial_count(count, quote, column):
    """A paper-wide budget cannot establish a per-cell trial count."""
    text = " ".join((quote or "").casefold().split())
    if count <= 0 or re.search(r"\b(?:avg|average|aggregate|overall|mean|total)\b", column, re.I):
        return False
    if re.search(r"\b(?:total|altogether|combined|across|demonstrations?|training examples?)\b", text):
        return False
    counts = re.findall(r"(?<![\d.,])(\d+)\s+(?:evaluation\s+)?(?:trials?|rollouts?|episodes?)\b", text)
    return counts == [str(count)]


def extract(agent: Agent[Chunk, ChunkFacts], pdf: Path, pages: list[int], prompt: str) -> ChunkFacts:
    result = agent.run_sync(prompt, deps=Chunk(pdf, pages)).output
    for item in result.table_results:
        if item.page not in pages:
            raise ValueError("Result outside the requested PDF pages")
        if item.trials is not None and not local_trial_count(item.trials, item.trials_quote, item.evaluation_column):
            item.trials, item.trials_quote = None, None
    pending = [
        item for item in result.table_results
        if item.page in pages and item.trials is None and not item.trials_quote
        and re.fullmatch(r"table\s+(?:[ivxlcdm]+|\d+)", item.table.strip(), re.I)
        and not re.search(r"average|aggregate|overall|mean|total", item.evaluation_column, re.I)
    ]
    if pending:
        with pdfplumber.open(pdf) as doc:
            for page in sorted({item.page for item in pending}):
                lines = doc.pages[page - 1].extract_text_lines(return_chars=False)
                for item in (candidate for candidate in pending if candidate.page == page):
                    evidence = per_domain_trials(lines, item.table)
                    if evidence:
                        item.trials, item.trials_quote = evidence
    return result


def register(ctx: Context, pdf: Path, origin: str | None = None) -> Paper:
    """The PDF in kdb.media. Registering the same file again changes nothing."""
    pdf = Path(pdf).absolute()
    RegisterMedia().submit(ctx, {"path": str(pdf), "origin": origin or f"https://arxiv.org/abs/{pdf.stem}"})
    return Paper(pdf, sha256_of(pdf.read_bytes()))

def readable_pdf_chunks(pdf: Path, pages_per_chunk: int = 3):
    if pages_per_chunk < 1:
        raise ValueError("pages_per_chunk must be positive")

    from .sections import reference_cuts
    ordered = [page.extract_text() or "" for page in PdfReader(pdf).pages]
    cuts = reference_cuts(ordered)

    with pdfplumber.open(pdf) as doc:
        for offset in range(0, len(doc.pages), pages_per_chunk):
            pages, parts = [], []

            for i in range(offset, min(offset + pages_per_chunk, len(doc.pages))):
                if i in cuts:
                    text = cuts[i]
                else:
                    text = doc.pages[i].extract_text(x_tolerance=2) or ""

                if text.strip():
                    pages.append(i + 1)
                    parts.append(f"=== page {i + 1} ===\n{text}")

            if pages:
                yield Chunk(pdf, pages), "\n".join(parts)

def ingest(ctx: Context, pdf: Path, agent: Agent[Chunk, ChunkFacts], context: int, pages_per_chunk: int = 3,
           origin: str | None = None, *, reviewer=None) -> Ingested:
    paper = register(ctx, pdf, origin)
    facts: list[Fact] = []
    table_items: list[TableResult] = []
    training_facts: list[TrainingFact] = []
    pages_read = set()
    for chunk, prompt in readable_pdf_chunks(paper.pdf, pages_per_chunk):
        print(f"正在读取 {paper.arxiv_id}，PDF 页码 {chunk.pages}", flush=True)

        prompt = (
            f"Document ID: {paper.arxiv_id}\n"
            f"PDF pages in this chunk: {chunk.pages}\n"
            f'When calling find_quote, use document="{paper.arxiv_id}". '
            "Use the PDF page number shown in the page heading. "
            "Copy the quoted sentence exactly from that page.\n\n"
            + prompt
        )

        pages_read.update(chunk.pages)
        guard.check(prompt, context)
        result = extract(agent, paper.pdf, chunk.pages, prompt)
        facts.extend(result.facts)
        table_items.extend(result.table_results)
        training_facts.extend(result.trained_on)

    # Process entities across all pages before resolving model and dataset links.
    tools = KdbTools(ctx.root, ctx=ctx)

    def verified(fact):
        match = tools.find_quote(paper.arxiv_id, fact.page, fact.quote)
        return match.found and len(match.boxes) == 1

    aliases = model_aliases(facts, verified)
    eligible = []
    for fact in supported_facts(paper.pdf, facts, pages_read, verified):
        if fact.kind == "model":
            fact = fact.model_copy(update={"entity": aliases.get(fact.entity.casefold(), fact.entity)})
        eligible.append(fact)
    # Create datasets from their evidenced collection before processing secondary mentions.
    eligible.sort(key=lambda f: 0 if f.kind == "dataset" and f.collection else 1)
    rows = write_rows(ctx, paper, eligible)

    for relation in training_facts:
        model_name = canonical_entity_name("model", aliases.get(relation.model.casefold(), relation.model))
        dataset_name = canonical_entity_name("dataset", relation.dataset)

        model_iri = ctx.iri_base + "models/" + quote(model_name.casefold(), safe="")
        dataset_iri = ctx.iri_base + "datasets/" + quote(dataset_name.casefold(), safe="")

        if tools.get_object(model_iri) is None or tools.get_object(dataset_iri) is None:
            print(
                f"Deferred training relation on page {relation.page}: "
                f"check model {model_name!r} and dataset {dataset_name!r}."
            )
            continue

        before = ctx.lake.snapshot()
        iri = write_training_fact(ctx, tools, paper, relation, model_iri, dataset_iri)
        path = f"trained_on/{iri}"
        if ctx.lake.snapshot() != before and path not in rows:
            rows.append(path)

    rows.extend(process_tables(ctx, paper, table_items, tools, aliases, facts, pages_read))
    if reviewer is not None:
        from .disputes import review
        rows.extend(review(ctx, paper.sha256, reviewer, context))
    return Ingested(paper, facts, rows, check(ctx, rows))


def check(ctx: Context, rows: list[str]) -> Checked:
    """okf-validate and okf-ground on these rows only, so an error an earlier ingest left does not fail this one.

    Name each row <table>/<iri>: that is the path of every finding on it."""
    return KdbTools(ctx.root, ctx=ctx).check_pages(rows) if rows else Checked()


def write_rows(ctx: Context, paper: Paper, facts: list[Fact]) -> list[str]:
    title, version = read_paper_metadata(paper.pdf)
    changed_rows = write_paper_row(ctx, paper, title, version)
    tools = KdbTools(ctx.root, ctx=ctx)

    for fact in facts:
        if fact.kind not in ("model", "dataset"):
            continue

        changed = write_entity_fact(ctx, tools, paper, fact)
        if changed is not None and changed not in changed_rows:
            changed_rows.append(changed)

    return changed_rows

def canonical_entity_name(kind: str, name: str) -> str:
    name = " ".join(name.split())

    if kind == "dataset" and name.casefold() in {
        "openx",
        "open x-embodiment",
        "open x-embodiment dataset",
        "open x-embodiment robot dataset",
    }:
        return "Open X-Embodiment dataset"

    return name

def write_entity_fact(
    ctx: Context, tools: KdbTools, paper: Paper, fact: Fact
) -> str | None:
    table = {"model": "models", "dataset": "datasets"}[fact.kind]
    name = canonical_entity_name(fact.kind, fact.entity)
    if not name:
        raise ValueError("实体名称为空，无法写入记录。")

    slug = quote(name.casefold(), safe="")
    iri = f"{ctx.iri_base}{table}/{slug}"
    existing = tools.get_object(iri)

    # Require a cited collection method for each new dataset.
    if fact.kind == "dataset" and existing is None and not fact.collection:
        print(f"暂缓新建数据集 {name}：第 {fact.page} 页的事实未提供采集方式。")
        return None

    match = tools.find_quote(paper.arxiv_id, fact.page, fact.quote)
    if not match.found or len(match.boxes) != 1:
        print(f"跳过 {name}：引文在第 {fact.page} 页匹配到 {len(match.boxes)} 处。")
        return None

    bbox = match.boxes[0]
    evidence = {
        "sha256": paper.sha256,
        "page": fact.page,
        "quote": fact.quote,
        "bbox": bbox,
    }

    stored = existing or {}
    old_evidence = stored.get("evidence") or []
    new_evidence = not any(
        all(item.get(key) == value for key, value in evidence.items())
        for item in old_evidence
    )

    row = {"iri": iri}
    if existing is None:
        row["title"] = name
        row["description"] = fact.sentence

    if new_evidence:
        row["evidence"] = [*old_evidence, evidence]

    if fact.kind == "dataset":
        old_methods = stored.get("collection") or []
        methods = list(dict.fromkeys([*old_methods, *fact.collection]))
        if methods != old_methods:
            row["collection"] = methods

    # A key-only update leaves evidence and collection methods unchanged.
    if len(row) == 1:
        return None

    if new_evidence:
        marked = ctx.root / "annotated" / paper.pdf.name
        marks = [(fact.page, fact.quote, f"{name} {fact.kind} evidence", bbox)]
        if highlight(paper.pdf, marked, marks) != [True]:
            raise ValueError(f"第 {fact.page} 页的引文高亮失败。")

        RegisterMedia().submit(ctx, {
            "path": f"annotated/{paper.pdf.name}",
            "origin": "highlights by kdb ingest",
            "annotates": paper.sha256,
        })

    params = {
        "class_iri": f"https://kdb.aegean.ai/vla/classes/{fact.kind}",
        "rows": [row],
    }
    action = UpsertObjects()
    plan = action.dry_run(ctx, params)
    if not plan.row_edits:
        return None

    action.submit(ctx, params, plan)
    return f"{table}/{iri}"

def write_paper_row(ctx: Context, paper: Paper, title: str, version: str | None = None) -> list[str]:
    iri = ctx.iri_base + "papers/" + paper.arxiv_id
    row = {
        "iri": iri,
        "title": title,
        "arxiv_id": paper.arxiv_id,
        "media": paper.sha256,
    }
    if version is not None:
        row["version"] = version

    params = {
        "class_iri": "https://kdb.aegean.ai/vla/classes/paper",
        "rows": [row],
    }
    action = UpsertObjects()
    plan = action.dry_run(ctx, params)

    if not plan.row_edits:
        return []

    action.submit(ctx, params, plan)
    return [f"papers/{iri}"]

def _recover_subscript_title(words, title):
    """Recover a single-symbol heading with a numeric subscript and subtitle."""
    if len(title) != 1 or not title.isalpha() or not words or words[0]["text"] != title:
        return title
    head = words[0]
    size = head["size"]
    digits = []
    for i, word in enumerate(words[1:], 1):
        if word["text"] == ":":
            break
        if not (0.5 * size <= word["size"] <= 0.85 * size
                and 0 <= word["top"] - head["top"] <= 0.65 * size):
            return title
        digits.append(word["text"])
    else:
        return title
    number = "".join(digits)
    if not re.fullmatch(r"[0-9]+(?:[.][0-9]+)?", number):
        return title
    parts = []
    for word in words[i:]:
        if not (0.92 * size <= word["size"] <= 1.02 * size
                and abs(word["top"] - head["top"]) <= 2.6 * size):
            break
        parts.append(word["text"])
    return title + number + ": " + " ".join(parts[1:]) if len(parts) >= 3 else title


def read_paper_metadata(pdf: Path) -> tuple[str, str | None]:
    # Look for a horizontal title in the upper half of page one using the largest font.
    with pdfplumber.open(pdf) as doc:
        page = doc.pages[0]
        words = page.extract_words(extra_attrs=["size"], x_tolerance=2)
        candidates = [
            word for word in words
            if word["upright"] and word["top"] < page.height / 2
        ]
        if not candidates:
            raise ValueError(f"{pdf.name} 首页没有可读取的标题文字")

        largest = max(round(word["size"], 1) for word in candidates)
        title = " ".join(
            word["text"] for word in candidates
            if round(word["size"], 1) == largest
        )

        title = _recover_subscript_title(candidates, title)

    # Accept only versions attached to the current paper ID, such as 2406.09246v3.
    first_page_text = PdfReader(pdf).pages[0].extract_text() or ""
    pattern = rf"arXiv:\s*{re.escape(pdf.stem)}(v\d+)\b"
    match = re.search(pattern, first_page_text, flags=re.IGNORECASE)
    version = match.group(1).lower() if match else None

    return title, version

def write_training_fact(
    ctx: Context,
    tools: KdbTools,
    paper: Paper,
    fact: TrainingFact,
    model_iri: str,
    dataset_iri: str,
) -> str:
    """Store a grounded training relation and return its IRI."""
    for table, iri in (("models", model_iri), ("datasets", dataset_iri)):
        found = ctx.lake.con.execute(
            f"SELECT 1 FROM {table} WHERE iri = ?", [iri]
        ).fetchone()
        if found is None:
            raise ValueError(f"Missing endpoint in {table}: {iri}")

    match = tools.find_quote(paper.arxiv_id, fact.page, fact.quote)
    if not match.found or len(match.boxes) != 1:
        raise ValueError(
            f"Expected one quote match on page {fact.page}, "
            f"found {len(match.boxes)}."
        )

    evidence = {
        "sha256": paper.sha256,
        "page": fact.page,
        "quote": fact.quote,
        "bbox": match.boxes[0],
    }

    # Identify each training relationship by model, dataset, and role.
    key = "/".join(quote(part, safe="") for part in (
        model_iri, dataset_iri, fact.role
    ))
    iri = f"{ctx.iri_base}trained-on/{key}"
    existing = tools.get_object(iri) or {}
    old_evidence = existing.get("evidence") or []

    marked = ctx.root / "annotated" / paper.pdf.name
    bbox = evidence["bbox"]

    if not already_highlighted(marked, fact.page, bbox):
        marks = [(fact.page, fact.quote, "Training relation evidence", bbox)]
        if highlight(paper.pdf, marked, marks) != [True]:
            raise ValueError(f"Could not highlight the quote on page {fact.page}.")

    RegisterMedia().submit(ctx, {
        "path": f"annotated/{paper.pdf.name}",
        "origin": "highlights by kdb ingest",
        "annotates": paper.sha256,
    })

    if any(
        item.get("sha256") == paper.sha256
        and item.get("page") == fact.page
        and item.get("quote") == fact.quote
        for item in old_evidence
    ):
        return iri

    row = {
        "iri": iri,
        "model": model_iri,
        "dataset": dataset_iri,
        "role": fact.role,
        "evidence": [*old_evidence, evidence],
    }
    params = {
        "class_iri": "https://kdb.aegean.ai/vla/classes/trained-on",
        "rows": [row],
    }
    action = UpsertObjects()
    plan = action.dry_run(ctx, params)
    action.submit(ctx, params, plan)
    return iri