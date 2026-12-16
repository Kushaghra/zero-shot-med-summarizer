"""Zero-shot structured summarization of medical reports, with and without RAG.

Two methods:
  * zero_shot: the whole report goes into one prompt.
  * rag: the report is split into chunks, embedded into a FAISS index
    (LangChain), and only the chunks most relevant to each summary field are
    retrieved and given to the LLM. This keeps the prompt short and focused.
"""
import json
import re

from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

SUMMARY_KEYS = [
    "age",
    "sex",
    "visit_motivation",
    "medical_history",
    "symptoms",
    "diagnosis",
    "treatments",
]

PROMPT_TEMPLATE = """Read the medical report below and summarize it.
Return ONLY a valid JSON object with exactly these keys:
- "age": patient age as a number in years, or "None"
- "sex": "female", "male", or "None" (a pregnant patient is female)
- "visit_motivation": why the patient came in (one sentence)
- "medical_history": relevant past conditions, or "None"
- "symptoms": main symptoms, comma-separated
- "diagnosis": final or working diagnosis
- "treatments": treatments, procedures or prescriptions, or "None"
Use only facts stated in the report. Do not invent anything.

REPORT:
{report}

JSON:"""

# One retrieval query per summary field.
FIELD_QUERIES = [
    "patient age, sex, years old, man, woman",
    "reason for visit, presented with, chief complaint, admitted",
    "past medical history, previous conditions, family history",
    "symptoms, pain, fever, complained of",
    "diagnosis, diagnosed with, findings, imaging, biopsy, tests",
    "treatment, surgery, medication, prescribed, therapy, discharged",
]

_EMBEDDINGS = None


def get_embeddings(device: str = "cuda"):
    """Load the sentence-embedding model once and reuse it."""
    global _EMBEDDINGS
    if _EMBEDDINGS is None:
        _EMBEDDINGS = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            model_kwargs={"device": device},
        )
    return _EMBEDDINGS


def build_prompt(report_text: str) -> str:
    return PROMPT_TEMPLATE.format(report=report_text)


def retrieve_context(report_text: str, k_per_field: int = 1, chunk_size: int = 400,
                     embeddings=None) -> str:
    """RAG step: return only the report chunks relevant to the summary fields."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=50)
    chunks = splitter.split_text(report_text)
    if len(chunks) <= 3:  # short report: nothing to filter
        return report_text
    store = FAISS.from_texts(chunks, embeddings or get_embeddings())
    # Always keep the opening chunk: case notes almost always state the
    # patient's age, sex and presenting complaint in the first sentence.
    picked = {chunks[0]}
    for query in FIELD_QUERIES:
        for doc in store.similarity_search(query, k=k_per_field):
            picked.add(doc.page_content)
    # Keep the chunks in their original order so the text still reads naturally.
    return "\n...\n".join(c for c in chunks if c in picked)


def parse_json(text: str) -> dict:
    """Pull the first JSON object out of the model output; never crash."""
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            data = json.loads(match.group(0))
            if isinstance(data, dict):
                return {k: data.get(k, "None") for k in SUMMARY_KEYS}
        except json.JSONDecodeError:
            pass
    return {k: "None" for k in SUMMARY_KEYS} | {"diagnosis": text.strip()[:500]}


def is_valid_json(text: str) -> bool:
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return False
    try:
        return isinstance(json.loads(match.group(0)), dict)
    except json.JSONDecodeError:
        return False


def summarize_batch(llm, reports, method: str = "zero_shot", batch_size: int = 4,
                    max_chars: int = 6000):
    """Summarize many reports. method is 'zero_shot' or 'rag'."""
    if method == "rag":
        contexts = [retrieve_context(r) for r in reports]
    elif method == "zero_shot":
        contexts = [r[:max_chars] for r in reports]
    else:
        raise ValueError("method must be 'zero_shot' or 'rag'")
    raw = llm.generate([build_prompt(c) for c in contexts], batch_size=batch_size)
    return [parse_json(r) for r in raw], raw, contexts


def summarize_report(llm, report_text: str, method: str = "rag") -> dict:
    """Summarize a single report (e.g. a PDF)."""
    summaries, _, _ = summarize_batch(llm, [report_text], method=method, batch_size=1)
    return summaries[0]
