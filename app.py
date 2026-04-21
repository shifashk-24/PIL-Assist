import base64
import json
import os
import re
import sqlite3
import uuid
from datetime import datetime
from functools import wraps
from pathlib import Path

import requests
from dotenv import load_dotenv
from flask import Flask, Response, jsonify, request, send_from_directory, session, redirect, stream_with_context
from pypdf import PdfReader
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer
from werkzeug.security import check_password_hash, generate_password_hash

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
UPLOADS_DIR = BASE_DIR / "uploads"
GENERATED_DIR = BASE_DIR / "generated"
DB_PATH = BASE_DIR / "pilassist.db"
LEGAL_DATASET_PATH = BASE_DIR / "legal_reference_dataset.json"

UPLOADS_DIR.mkdir(exist_ok=True)
GENERATED_DIR.mkdir(exist_ok=True)

if LEGAL_DATASET_PATH.exists():
    LEGAL_REFERENCE_DATA = json.loads(LEGAL_DATASET_PATH.read_text(encoding="utf-8"))
else:
    LEGAL_REFERENCE_DATA = {"topics": []}

APP_PORT = int(os.getenv("PORT", "3001"))
SECRET_KEY = os.getenv("SECRET_KEY", "dev-secret-change-me")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.1:8b")
OLLAMA_VISION_MODEL = os.getenv("OLLAMA_VISION_MODEL", OLLAMA_MODEL)
OLLAMA_FAST_MODEL = os.getenv("OLLAMA_FAST_MODEL", OLLAMA_MODEL)
OLLAMA_FAST_VISION_MODEL = os.getenv("OLLAMA_FAST_VISION_MODEL", OLLAMA_VISION_MODEL)
OLLAMA_KEEP_ALIVE = os.getenv("OLLAMA_KEEP_ALIVE", "30m")
GOOGLE_CLIENT_ID = os.getenv("GOOGLE_CLIENT_ID", "")
GOOGLE_CLIENT_SECRET = os.getenv("GOOGLE_CLIENT_SECRET", "")
GOOGLE_REDIRECT_URI = os.getenv("GOOGLE_REDIRECT_URI", f"http://localhost:{APP_PORT}/auth/google/callback")

MAX_FILE_MB = int(os.getenv("MAX_FILE_MB", "100"))
MAX_PDF_CHARS = int(os.getenv("MAX_PDF_CHARS", "1200000"))
TOP_K_CHUNKS = int(os.getenv("TOP_K_CHUNKS", "4"))
MAX_CONTEXT_CHARS = int(os.getenv("MAX_CONTEXT_CHARS", "12000"))
MAX_OUTPUT_TOKENS = int(os.getenv("MAX_OUTPUT_TOKENS", "500"))
HISTORY_TURNS = int(os.getenv("HISTORY_TURNS", "4"))

app = Flask(__name__, static_folder=str(BASE_DIR), static_url_path="")
app.secret_key = SECRET_KEY
app.config["MAX_CONTENT_LENGTH"] = MAX_FILE_MB * 1024 * 1024
WELCOME_MESSAGE = (
    "? Welcome to PILGPT - AI Assistant for Public Interest Litigation.\n\n"
    "I can help you with:\n"
    "- PIL legal questions\n"
    "- Checking admissibility of a PIL\n"
    "- Analyzing uploaded legal documents\n"
    "- Generating court-ready PIL drafts\n\n"
    "Ask your legal question to begin."
)


# ---------- DB ----------
def db_conn():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    with db_conn() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                email TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS conversations (
                id TEXT PRIMARY KEY,
                user_id INTEGER NOT NULL,
                title TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS conversation_documents (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id TEXT NOT NULL,
                file_name TEXT NOT NULL,
                type TEXT NOT NULL,
                chunks_json TEXT NOT NULL,
                uploaded_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS conversation_messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id TEXT NOT NULL,
                role TEXT NOT NULL,
                text TEXT NOT NULL,
                link_url TEXT,
                created_at TEXT NOT NULL
            );
            """
        )
        cols = [r["name"] for r in conn.execute("PRAGMA table_info(users)").fetchall()]
        if "google_sub" not in cols:
            conn.execute("ALTER TABLE users ADD COLUMN google_sub TEXT")
        conn.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_users_google_sub ON users(google_sub)")
        # Migrate older conversations schema (from previous backend versions)
        conv_cols = [r["name"] for r in conn.execute("PRAGMA table_info(conversations)").fetchall()]
        if "user_id" not in conv_cols:
            conn.execute("ALTER TABLE conversations ADD COLUMN user_id INTEGER DEFAULT 0")
        if "title" not in conv_cols:
            conn.execute("ALTER TABLE conversations ADD COLUMN title TEXT DEFAULT 'New conversation'")
        if "updated_at" not in conv_cols:
            conn.execute("ALTER TABLE conversations ADD COLUMN updated_at TEXT")

        conn.execute("UPDATE conversations SET title = COALESCE(NULLIF(title,''), 'New conversation')")
        conn.execute("UPDATE conversations SET updated_at = COALESCE(updated_at, created_at, ?)", (now_iso(),))


# ---------- Helpers ----------
def now_iso():
    return datetime.utcnow().isoformat()


def normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def chunk_text(text: str, chunk_size: int = 2800, overlap: int = 300):
    clean = normalize_whitespace(text)
    if not clean:
        return []
    chunks = []
    start = 0
    while start < len(clean):
        end = min(start + chunk_size, len(clean))
        chunks.append(clean[start:end])
        if end >= len(clean):
            break
        start = max(0, end - overlap)
    return chunks


def get_mode_limits(mode: str):
    if mode == "draft":
        return {
            "context_chars": max(MAX_CONTEXT_CHARS, 18000),
            "output_tokens": max(MAX_OUTPUT_TOKENS, 1800),
            "history_turns": max(HISTORY_TURNS, 4),
            "top_k": max(TOP_K_CHUNKS, 6),
        }
    if mode == "admissibility":
        return {
            "context_chars": min(MAX_CONTEXT_CHARS, 6000),
            "output_tokens": min(MAX_OUTPUT_TOKENS, 260),
            "history_turns": min(HISTORY_TURNS, 2),
            "top_k": min(TOP_K_CHUNKS, 2),
        }
    return {
        "context_chars": min(MAX_CONTEXT_CHARS, 4000),
        "output_tokens": min(MAX_OUTPUT_TOKENS, 180),
        "history_turns": min(HISTORY_TURNS, 1),
        "top_k": 1,
    }


def get_model_for_mode(mode: str, image_base64s):
    if mode == "draft":
        return OLLAMA_VISION_MODEL if image_base64s else OLLAMA_MODEL
    return OLLAMA_FAST_VISION_MODEL if image_base64s else OLLAMA_FAST_MODEL


def get_fallback_model(mode: str, image_base64s):
    return OLLAMA_VISION_MODEL if image_base64s else OLLAMA_MODEL


def ollama_error_text(response):
    try:
        data = response.json()
        return data.get("error") or response.text
    except Exception:
        return response.text


def truncate_context(text: str, mode: str):
    if not text:
        return ""
    limit = get_mode_limits(mode)["context_chars"]
    if len(text) <= limit:
        return text
    return f"{text[:limit]}\\n\\n[Context truncated for speed]"


def build_query_terms(question: str):
    stop = {
        "what", "when", "where", "which", "about", "under", "would", "should", "could", "there", "their", "from",
        "public", "interest", "litigation", "please", "draft", "check", "legal", "india",
    }
    words = re.findall(r"[a-zA-Z]{3,}", (question or "").lower())
    return [w for w in words if w not in stop]


def score_chunk(chunk: str, terms):
    lower = (chunk or "").lower()
    score = 0
    for term in terms:
        score += lower.count(term)
    if re.search(r"article\s+32|article\s+226|locus\s+standi|maintainability|writ\s+petition", lower):
        score += 2
    return score


def select_relevant_chunks(question: str, docs, mode: str):
    limits = get_mode_limits(mode)
    top_k = limits["top_k"]
    terms = build_query_terms(question)
    scored = []
    for doc in docs:
        for i, chunk in enumerate(doc["chunks"]):
            scored.append(
                {
                    "file_name": doc["file_name"],
                    "chunk_index": i + 1,
                    "score": score_chunk(chunk, terms),
                    "text": chunk,
                }
            )
    scored.sort(key=lambda x: x["score"], reverse=True)
    top = scored[:top_k]
    if not top or all(x["score"] == 0 for x in top):
        return scored[:top_k]
    return top


def sanitize_draft_text(text: str):
    cleaned = (text or "").replace("\r", "")
    cleaned = re.sub(r"[^\x09\x0A\x0D\x20-\x7E]", "", cleaned)
    cleaned = re.sub(r"[ \t]+\n", "\n", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)

    out = []
    for line in cleaned.split("\n"):
        stripped = line.rstrip()
        if not stripped:
            out.append(stripped)
            continue
        letters = len(re.findall(r"[A-Za-z]", stripped))
        digits = len(re.findall(r"[0-9]", stripped))
        symbols = len(re.findall(r"[^A-Za-z0-9\s]", stripped))
        if letters == 0 and digits == 0 and symbols > 8:
            continue
        if re.search(r"(.)\1{6,}", stripped):
            continue
        out.append(stripped)

    cleaned = re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip()

    marker = "Applicable Constitutional Articles and Statutory Provisions"
    if marker.lower() not in cleaned.lower():
        cleaned += (
            "\n\nApplicable Constitutional Articles and Statutory Provisions (to be verified):\n"
            "- Article 32 and/or Article 226 (writ jurisdiction)\n"
            "- Article 14 (equality before law)\n"
            "- Article 21 (right to life and dignity)\n"
            "- Article 19(1)(a)/(b)/(g) where facts require\n"
            "- Directive Principles such as Articles 39A and 48A where relevant\n"
            "- Subject-specific statute/rules based on facts (cite after verification)."
        )
    return cleaned


def title_case_from_prompt(question: str):
    cleaned = normalize_whitespace(question).strip(". ")
    if not cleaned:
        return "Public Interest Litigation"
    words = cleaned.split()
    short = " ".join(words[:18])
    return short[:140]


def infer_jurisdiction_line(question: str, draft_text: str):
    haystack = f"{question} {draft_text}".lower()
    if "high court" in haystack or "article 226" in haystack:
        return "WRIT PETITION UNDER ARTICLE 226 OF THE CONSTITUTION OF INDIA"
    return "WRIT PETITION UNDER ARTICLE 32 OF THE CONSTITUTION OF INDIA"


def infer_legal_provisions(question: str, draft_text: str):
    haystack = f"{question} {draft_text}".lower()
    provisions = []
    seen = set()

    for topic in LEGAL_REFERENCE_DATA.get("topics", []):
        keywords = topic.get("keywords", [])
        if any(keyword.lower() in haystack for keyword in keywords):
            for item in topic.get("provisions", []):
                if item not in seen:
                    provisions.append(item)
                    seen.add(item)

    if "rti" in haystack or "right to information" in haystack:
        for item in [
            "Article 19(1)(a) of the Constitution of India read with Articles 14 and 21, as applicable.",
            "Sections 2(f), 2(j), 3, 6, 7, 8, 19, 20, 22, 27, and 28 of the Right to Information Act, 2005, as relevant to the facts.",
            "The Right to Information (Regulation of Fee and Cost) Rules, 2005 and any impugned RTI rules, notifications, or fee rules requiring judicial scrutiny.",
        ]:
            if item not in seen:
                provisions.append(item)
                seen.add(item)

    if "environment" in haystack or "pollution" in haystack or "forest" in haystack:
        for item in [
            "Articles 14, 21, 48A, and 51A(g) of the Constitution of India.",
            "The Environment (Protection) Act, 1986 and the rules framed thereunder, as applicable.",
        ]:
            if item not in seen:
                provisions.append(item)
                seen.add(item)

    if "education" in haystack or "school" in haystack or "students" in haystack:
        for item in [
            "Articles 14, 21, and 21A of the Constitution of India, as applicable.",
            "The Right of Children to Free and Compulsory Education Act, 2009, where relevant.",
        ]:
            if item not in seen:
                provisions.append(item)
                seen.add(item)

    return provisions


def infer_dataset_grounds(question: str, draft_text: str):
    haystack = f"{question} {draft_text}".lower()
    grounds = []
    seen = set()
    for topic in LEGAL_REFERENCE_DATA.get("topics", []):
        keywords = topic.get("keywords", [])
        if any(keyword.lower() in haystack for keyword in keywords):
            for item in topic.get("grounds", []):
                if item not in seen:
                    grounds.append(item)
                    seen.add(item)
    return grounds


def infer_dataset_sources(question: str, draft_text: str):
    haystack = f"{question} {draft_text}".lower()
    sources = []
    seen = set()
    for topic in LEGAL_REFERENCE_DATA.get("topics", []):
        keywords = topic.get("keywords", [])
        if any(keyword.lower() in haystack for keyword in keywords):
            for item in topic.get("sources", []):
                url = item.get("url", "")
                if url and url not in seen:
                    sources.append(item)
                    seen.add(url)
    return sources


def get_core_pil_items(kind: str):
    return LEGAL_REFERENCE_DATA.get("core", {}).get(kind, [])


def split_sections_from_draft(text: str):
    section_aliases = {
        "facts": ["facts in brief", "case in brief", "brief facts", "facts"],
        "questions": ["questions of law", "questions for consideration", "questions", "issues raised", "issues"],
        "articles": ["applicable constitutional articles and statutory provisions", "constitutional articles and statutory provisions", "applicable provisions"],
        "grounds": ["grounds"],
        "prayer": ["prayer", "final prayers", "prayers", "reliefs sought"],
        "interim": ["interim relief", "interim prayers", "interim reliefs"],
        "affidavit": ["affidavit", "verification"],
    }
    sections = {key: [] for key in section_aliases}
    sections["intro"] = []
    current = "intro"

    for raw_line in (text or "").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        normalized = re.sub(r"[^a-z ]", "", line.lower()).strip()
        matched = None
        for key, aliases in section_aliases.items():
            if normalized in aliases:
                matched = key
                break
        if matched:
            current = matched
            continue
        sections[current].append(line)
    return sections


def split_numbered_paragraphs(lines):
    paragraphs = []
    current = []
    for line in lines:
        if re.match(r"^\(?\d+\)?[.)]?\s+", line):
            if current:
                paragraphs.append(" ".join(current).strip())
            current = [re.sub(r"^\(?\d+\)?[.)]?\s+", "", line).strip()]
        else:
            current.append(line.strip())
    if current:
        paragraphs.append(" ".join(current).strip())
    return [p for p in paragraphs if p]


def split_prose_into_paragraphs(lines, max_sentences=2):
    text = normalize_whitespace(" ".join(lines))
    if not text:
        return []
    sentences = re.split(r"(?<=[.!?])\s+", text)
    sentences = [s.strip() for s in sentences if s.strip()]
    if not sentences:
        return [text]

    paragraphs = []
    current = []
    for sentence in sentences:
        current.append(sentence)
        if len(current) >= max_sentences:
            paragraphs.append(" ".join(current).strip())
            current = []
    if current:
        paragraphs.append(" ".join(current).strip())
    return paragraphs


def ensure_numbered_paragraphs(lines, start=1):
    paragraphs = split_numbered_paragraphs(lines)
    if not paragraphs:
        paragraphs = split_prose_into_paragraphs(lines, max_sentences=2)
    if not paragraphs:
        return []
    return [f"{idx}) {para}" for idx, para in enumerate(paragraphs, start)]


def ensure_lettered_items(lines):
    items = []
    raw_items = split_prose_into_paragraphs(lines, max_sentences=1) or lines
    for line in raw_items:
        stripped = re.sub(r"^[-*]\s*", "", line).strip()
        stripped = re.sub(r"^[a-zA-Z][.)]\s+", "", stripped).strip()
        if stripped:
            items.append(stripped)
    if not items:
        return []
    letters = "abcdefghijklmnopqrstuvwxyz"
    return [f"{letters[idx]}) {item}" for idx, item in enumerate(items[:26])]


def extract_party_details(*texts, petitioner_override="", organization_override=""):
    combined = "\n".join([text for text in texts if text]).strip()
    default_name = "[Petitioner Name / Organization]"
    petitioner_override = re.sub(r"\s+", " ", (petitioner_override or "")).strip(" \t\r\n,.;:-")
    organization_override = re.sub(r"\s+", " ", (organization_override or "")).strip(" \t\r\n,.;:-")
    if not combined:
        if petitioner_override and organization_override:
            return {
                "display_name": petitioner_override,
                "representation_line": f"For and on behalf of {organization_override}, through its Authorized Representative,",
                "signature_name": petitioner_override,
                "affidavit_identity": f"{petitioner_override}, authorized representative of {organization_override}",
            }
        if organization_override:
            return {
                "display_name": organization_override,
                "representation_line": "Through its Authorized Representative,",
                "signature_name": organization_override,
                "affidavit_identity": f"the authorized representative of {organization_override}",
            }
        if petitioner_override:
            return {
                "display_name": petitioner_override,
                "representation_line": "",
                "signature_name": petitioner_override,
                "affidavit_identity": petitioner_override,
            }
        return {
            "display_name": default_name,
            "representation_line": "Through its Authorized Representative,",
            "signature_name": "Petitioner",
            "affidavit_identity": "the petitioner / authorized representative above named",
        }

    def clean(value):
        return re.sub(r"\s+", " ", (value or "")).strip(" \t\r\n,.;:-")

    def search(patterns):
        for pattern in patterns:
            match = re.search(pattern, combined, flags=re.IGNORECASE)
            if match:
                value = clean(match.group(1))
                if value:
                    return value
        return ""

    petitioner = search(
        [
            r"\bpetitioner\s*(?:name)?\s*[:\-]\s*([^\n,]+)",
            r"\bname of petitioner\s*[:\-]\s*([^\n,]+)",
            r"\bpetitioner is\s+([A-Z][A-Za-z .'-]{2,})",
            r"\bfiled by\s+([A-Z][A-Za-z .'-]{2,})",
            r"\bsubmitted by\s+([A-Z][A-Za-z .'-]{2,})",
            r"\bI,\s*([A-Z][A-Za-z .'-]{2,})\b",
        ]
    )
    organization = search(
        [
            r"\b(?:organisation|organization|org|ngo|society|trust|association|company|institution|foundation|committee|union|federation)\s*(?:name)?\s*[:\-]\s*([^\n,]+)",
            r"\bon behalf of\s+([^\n,]+)",
        ]
    )
    petitioner = petitioner_override or petitioner
    organization = organization_override or organization

    if petitioner and organization:
        return {
            "display_name": petitioner,
            "representation_line": f"For and on behalf of {organization}, through its Authorized Representative,",
            "signature_name": petitioner,
            "affidavit_identity": f"{petitioner}, authorized representative of {organization}",
        }
    if organization:
        return {
            "display_name": organization,
            "representation_line": "Through its Authorized Representative,",
            "signature_name": organization,
            "affidavit_identity": f"the authorized representative of {organization}",
        }
    if petitioner:
        return {
            "display_name": petitioner,
            "representation_line": "",
            "signature_name": petitioner,
            "affidavit_identity": petitioner,
        }
    return {
        "display_name": default_name,
        "representation_line": "Through its Authorized Representative,",
        "signature_name": "Petitioner",
        "affidavit_identity": "the petitioner / authorized representative above named",
    }


def build_standard_petition(question: str, draft_text: str, petitioner_name: str = "", organization_name: str = ""):
    sections = split_sections_from_draft(draft_text)
    year = datetime.utcnow().year
    article_line = infer_jurisdiction_line(question, draft_text)
    party = extract_party_details(question, draft_text, petitioner_override=petitioner_name, organization_override=organization_name)
    intro_paras = ensure_numbered_paragraphs(sections["intro"], start=1)
    if not intro_paras:
        intro_paras = [
            "1) That the present writ petition is being filed in public interest seeking appropriate writ, order, or direction in relation to the subject matter set out hereinbelow.",
            "2) That the petitioner submits that the issues raised affect the public at large and involve enforcement of constitutional and legal rights requiring intervention of this Hon'ble Court.",
        ]

    facts_paras = ensure_numbered_paragraphs(sections["facts"], start=len(intro_paras) + 1)
    base_fact_no = len(intro_paras) + 1
    if not facts_paras:
        facts_paras = [f"{base_fact_no}) The material facts, as presently available, arise from the following grievance: {title_case_from_prompt(question)}."]

    combined_paras = intro_paras + facts_paras
    if len(combined_paras) < 24:
        filler_start = len(combined_paras) + 1
        filler = [
            "The issues raised in the present petition disclose a continuing public injury affecting persons who may not be in a position to approach the Court individually.",
            "The cause projected in the petition is not in the nature of a private dispute but concerns legality, transparency, accountability, and protection of constitutional rights.",
            "The petitioner has gathered the presently available material and places reliance on the documents and record referred to in the petition, subject to further verification before filing.",
            "The impugned action, omission, policy, or practice appears to have a recurring effect and therefore calls for constitutional scrutiny in public interest.",
            "The petitioner submits that the matter raises substantial issues touching governance, legality, and protection of rights guaranteed under the Constitution of India.",
            "The cause of action is continuing in nature inasmuch as the consequences of the impugned conduct persist and continue to prejudice the public at large.",
            "The petitioner has no personal gain, private motive, or oblique purpose in approaching this Hon'ble Court and seeks relief solely in larger public interest.",
            "The present petition is being filed on the basis of facts presently available in the public domain and from the materials placed on record, with liberty to place additional documents if required.",
            "The balance of convenience lies in favour of judicial intervention as failure to grant relief may permit the continuation of an unlawful or unconstitutional state of affairs.",
            "There is no equally efficacious remedy capable of addressing the public law dimensions of the dispute in the same effective manner as the present writ jurisdiction.",
            "The petitioner respectfully submits that timely intervention by this Hon'ble Court is necessary to preserve constitutional safeguards and prevent further prejudice to affected persons.",
            "The subject matter of the present petition therefore warrants consideration as a public interest litigation in accordance with settled principles governing PIL jurisdiction.",
            "The facts and circumstances disclosed in the petition demonstrate sufficient public law elements to justify invocation of writ jurisdiction in larger public interest.",
            "The petitioner craves leave to rely upon additional facts, documents, precedents, and statutory materials at the time of filing or hearing, if necessary.",
            "No relief inconsistent with law is sought, and the petitioner confines the present proceedings to remedies properly grantable in constitutional writ jurisdiction.",
            "The present petition is drafted on the basis of the instructions and materials presently available and is intended to be settled, verified, and finalized before actual filing in Court.",
        ]
        needed = max(0, 24 - len(combined_paras))
        facts_paras.extend([f"{idx}) {text}" for idx, text in enumerate(filler[:needed], filler_start)])

    questions = ensure_lettered_items(sections["questions"])
    if not questions:
        questions = [
            "a) Whether the impugned action/inaction is arbitrary, illegal, or unconstitutional?",
            "b) Whether the matter discloses a public wrong affecting a determinate class or the public at large?",
            "c) Whether this Hon'ble Court ought to issue appropriate writs, directions, or orders in the interests of justice?",
        ]

    articles = ensure_lettered_items(sections["articles"])
    inferred_articles = infer_legal_provisions(question, draft_text)
    if inferred_articles:
        articles = inferred_articles + [re.sub(r"^[a-zA-Z][.)]\s+", "", item).strip() for item in articles if re.sub(r"^[a-zA-Z][.)]\s+", "", item).strip() not in inferred_articles]
    if not articles:
        articles = get_core_pil_items("articles") or [
            "Article 32 and/or Article 226 of the Constitution of India, as applicable.",
            "Article 14 of the Constitution of India.",
            "Article 21 of the Constitution of India.",
            "Other statutory provisions and rules relevant to the subject matter, to be verified before filing.",
        ]
    articles = ensure_lettered_items(articles)

    grounds = ensure_lettered_items(sections["grounds"])
    inferred_dataset_grounds = infer_dataset_grounds(question, draft_text)
    if inferred_dataset_grounds:
        grounds = ensure_lettered_items(inferred_dataset_grounds + [re.sub(r"^[a-zA-Z][.)]\s+", "", item).strip() for item in grounds])
    if not grounds:
        grounds = [
            "a) Because the impugned action appears arbitrary, unreasonable, and contrary to constitutional principles.",
            "b) Because the matter concerns public interest and affects rights or interests extending beyond an individual grievance.",
            "c) Because failure to intervene would result in continuing public injury and denial of effective remedies.",
        ]
    if len(grounds) < 6:
        filler_grounds = [
            "Because delegated powers, if any, cannot be exercised in a manner inconsistent with the parent statute or the Constitution.",
            "Because administrative action must satisfy the tests of reasonableness, proportionality, and non-arbitrariness.",
            "Because any measure that effectively defeats access to justice, transparency, or constitutional accountability is liable to be struck down.",
            "Because public authorities are bound to act fairly, transparently, and in furtherance of the public interest they are entrusted to serve.",
            "Because the impugned conduct is liable to judicial review on grounds of illegality, irrationality, and procedural impropriety.",
            "Because continuing failure to correct the impugned position would cause serious prejudice to affected citizens and the rule of law.",
        ]
        letters = "abcdefghijklmnopqrstuvwxyz"
        existing = len(grounds)
        for idx, item in enumerate(filler_grounds[: max(0, 6 - existing)], existing):
            grounds.append(f"{letters[idx]}) {item}")

    legal_support = []
    for item in get_core_pil_items("writs")[:3]:
        legal_support.append(f"The present petition may appropriately invoke the writ jurisdiction through {item}")
    for item in get_core_pil_items("doctrines")[:4]:
        legal_support.append(f"The legal framework also draws support from the {item}")
    for item in get_core_pil_items("cases")[:4]:
        legal_support.append(f"The petitioner may place reliance upon {item}")
    if legal_support:
        grounds = ensure_lettered_items(
            [re.sub(r"^[a-zA-Z][.)]\s+", "", g).strip() for g in grounds] + legal_support
        )

    prayers = ensure_lettered_items(sections["prayer"])
    if not prayers:
        prayers = [
            "a) Issue an appropriate writ, order, or direction in terms of the relief sought in the petition.",
            "b) Declare the impugned action, omission, policy, or practice illegal to the extent found contrary to law.",
            "c) Pass such other order(s) as this Hon'ble Court may deem fit in the facts and circumstances of the case.",
        ]

    interim = ensure_lettered_items(sections["interim"])
    affidavit = split_numbered_paragraphs(sections["affidavit"])
    dataset_sources = infer_dataset_sources(question, draft_text)
    if not affidavit:
        affidavit_text = f"I, {party['affidavit_identity']}, do hereby solemnly affirm that the contents of the present petition are true and correct to my knowledge and belief and that nothing material has been concealed therefrom."
        if dataset_sources:
            titles = ", ".join(src["title"] for src in dataset_sources[:4])
            affidavit_text += f" The petition has also been prepared with reference to materials including {titles}, subject to verification before filing."
        affidavit = [affidavit_text]

    cause_title = title_case_from_prompt(question).upper()
    lines = [
        "IN THE SUPREME COURT OF INDIA",
        "(CIVIL ORIGINAL JURISDICTION)",
        "PUBLIC INTEREST LITIGATION",
        f"WRIT PETITION (CIVIL) NO. ____ OF {year}",
        "",
        "IN THE MATTER OF:",
        "",
        party["display_name"],
    ]
    if party["representation_line"]:
        lines.append(party["representation_line"])
    lines.extend([
        "Full address and description to be verified before filing.                        ...Petitioner",
        "",
        "VERSUS",
        "",
        "Union of India / Appropriate Authority & Others                                   ...Respondents",
        "",
        article_line,
        "",
        f"A WRIT PETITION IN PUBLIC INTEREST IN RELATION TO {cause_title}.",
        "",
        "To,",
        "THE HON'BLE CHIEF JUSTICE OF INDIA AND HIS COMPANION JUDGES OF THE HON'BLE SUPREME COURT OF INDIA",
        "The humble petition of the petitioner above named",
        "",
        "MOST RESPECTFULLY SHOWETH:",
        "",
    ])
    lines.extend(intro_paras)
    lines.append("")
    lines.append("THE RESPONDENTS")
    lines.append("The respondents are public authorities / statutory authorities / instrumentalities whose acts, omissions, or failures are under challenge in the present petition.")
    lines.append("")
    lines.append("FACTS OF THE CASE")
    lines.extend(facts_paras)
    lines.append("")
    lines.append("ISSUES RAISED")
    lines.extend(questions)
    lines.append("")
    lines.append("GROUNDS")
    lines.extend(articles)
    if articles:
        lines.append("")
    lines.extend(grounds)
    lines.append("")
    lines.append("PRAYER CLAUSE")
    lines.extend(prayers)
    if interim:
        lines.append("")
        lines.append("INTERIM RELIEF")
        lines.extend(interim)
    lines.append("")
    lines.append("AFFIDAVIT")
    lines.extend(affidavit)
    lines.append("")
    lines.append("Place: __________")
    lines.append("Date: ___________")
    lines.append("")
    lines.append(party["signature_name"])
    lines.append("Through Counsel")
    lines.append("")
    lines.append("Counsel for the Petitioner")
    lines.append("Drawn By: __________")
    lines.append("Filed On: __________")
    return "\n".join(lines)


def create_draft_pdf(content: str, conversation_id: str):
    file_name = f"pil_draft_{conversation_id[:8]}_{int(datetime.utcnow().timestamp())}.pdf"
    file_path = GENERATED_DIR / file_name
    styles = getSampleStyleSheet()
    centered = ParagraphStyle(
        "CenteredPetition",
        parent=styles["Normal"],
        fontName="Times-Bold",
        fontSize=12,
        leading=16,
        alignment=1,
        spaceAfter=3,
    )
    title_centered = ParagraphStyle(
        "TitleCenteredPetition",
        parent=centered,
        fontSize=12.5,
        leading=17,
        spaceAfter=5,
    )
    body = ParagraphStyle(
        "BodyPetition",
        parent=styles["Normal"],
        fontName="Times-Roman",
        fontSize=12,
        leading=16,
        alignment=4,
        firstLineIndent=0,
        spaceAfter=5,
    )
    numbered_body = ParagraphStyle(
        "NumberedPetition",
        parent=body,
        leftIndent=18,
        firstLineIndent=-18,
        spaceAfter=6,
    )
    lettered_body = ParagraphStyle(
        "LetteredPetition",
        parent=body,
        leftIndent=18,
        firstLineIndent=-18,
        spaceAfter=6,
    )
    heading = ParagraphStyle(
        "HeadingPetition",
        parent=styles["Normal"],
        fontName="Times-Bold",
        fontSize=12,
        leading=16,
        alignment=0,
        textColor=colors.black,
        spaceBefore=8,
        spaceAfter=5,
    )
    party_block = ParagraphStyle(
        "PartyBlock",
        parent=styles["Normal"],
        fontName="Times-Roman",
        fontSize=12,
        leading=15,
        alignment=0,
        leftIndent=18,
        spaceAfter=3,
    )
    cause_title_style = ParagraphStyle(
        "CauseTitlePetition",
        parent=styles["Normal"],
        fontName="Times-Bold",
        fontSize=11.5,
        leading=16,
        alignment=4,
        spaceBefore=4,
        spaceAfter=6,
    )
    signature = ParagraphStyle(
        "SignatureBlock",
        parent=styles["Normal"],
        fontName="Times-Roman",
        fontSize=12,
        leading=15,
        alignment=2,
        spaceBefore=8,
        spaceAfter=3,
    )

    doc = SimpleDocTemplate(
        str(file_path),
        pagesize=A4,
        rightMargin=24 * mm,
        leftMargin=26 * mm,
        topMargin=18 * mm,
        bottomMargin=18 * mm,
    )

    story = []
    centered_titles = {
        "IN THE SUPREME COURT OF INDIA",
        "(CIVIL ORIGINAL JURISDICTION)",
        "PUBLIC INTEREST LITIGATION",
        "IN THE MATTER OF:",
        "VERSUS",
    }
    heading_lines = {
        "WRIT PETITION UNDER ARTICLE 32 OF THE CONSTITUTION OF INDIA",
        "WRIT PETITION UNDER ARTICLE 226 OF THE CONSTITUTION OF INDIA",
        "MOST RESPECTFULLY SHOWETH:",
        "FACTS OF THE CASE",
        "ISSUES RAISED",
        "GROUNDS",
        "PRAYER CLAUSE",
        "INTERIM RELIEF",
        "AFFIDAVIT",
    }
    party_markers = {
        "Through its Authorized Representative,",
        "Full address and description to be verified before filing.                        ...Petitioner",
        "Union of India / Appropriate Authority & Others                                   ...Respondents",
        "THE HON'BLE CHIEF JUSTICE OF INDIA AND HIS COMPANION JUDGES OF THE HON'BLE SUPREME COURT OF INDIA",
        "The humble petition of the petitioner above named",
    }

    for raw_line in (content or "").splitlines():
        line = raw_line.strip()
        if not line:
            story.append(Spacer(1, 4))
            continue

        safe_line = line.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        if line in centered_titles:
            story.append(Paragraph(safe_line, title_centered))
        elif line.startswith("WRIT PETITION (CIVIL) NO."):
            story.append(Paragraph(safe_line, centered))
        elif line in heading_lines:
            story.append(Paragraph(safe_line, heading))
        elif line.startswith("A WRIT PETITION IN PUBLIC INTEREST"):
            story.append(Paragraph(safe_line, cause_title_style))
        elif (
            line in party_markers
            or line.startswith("[Petitioner Name / Organization]")
            or line.startswith("For and on behalf of ")
            or line == "Through its Authorized Representative,"
            or line.startswith("To,")
        ):
            story.append(Paragraph(safe_line, party_block))
        elif line in {"Petitioner", "Through Counsel", "Counsel for the Petitioner"} or line.startswith("Drawn By:") or line.startswith("Filed On:"):
            story.append(Paragraph(safe_line, signature))
        elif line.endswith("Foundation") or line.endswith("Society") or line.endswith("Trust") or line.endswith("Association") or line.endswith("Committee"):
            story.append(Paragraph(safe_line, party_block))
        elif re.match(r"^\d+\)", line):
            story.append(Paragraph(safe_line, numbered_body))
        elif re.match(r"^[a-z]\)", line.lower()):
            story.append(Paragraph(safe_line, lettered_body))
        else:
            story.append(Paragraph(safe_line, body))

    doc.build(story)
    return file_name


def create_precedent_pdf(title: str, content: str):
    safe_name = re.sub(r"[^A-Za-z0-9]+", "_", (title or "precedent")).strip("_").lower()
    file_name = f"{safe_name[:50] or 'precedent'}_{int(datetime.utcnow().timestamp())}.pdf"
    file_path = GENERATED_DIR / file_name

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "PrecedentTitle",
        parent=styles["Normal"],
        fontName="Times-Bold",
        fontSize=14,
        leading=18,
        alignment=1,
        spaceAfter=10,
    )
    body_style = ParagraphStyle(
        "PrecedentBody",
        parent=styles["Normal"],
        fontName="Times-Roman",
        fontSize=12,
        leading=17,
        alignment=4,
        spaceAfter=7,
    )

    doc = SimpleDocTemplate(
        str(file_path),
        pagesize=A4,
        rightMargin=22 * mm,
        leftMargin=22 * mm,
        topMargin=18 * mm,
        bottomMargin=18 * mm,
    )

    story = [Paragraph((title or "Precedent").replace("&", "&amp;"), title_style), Spacer(1, 4)]
    for block in (content or "").split("\n\n"):
        text = block.strip()
        if not text:
            continue
        safe_text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace("\n", "<br/>")
        story.append(Paragraph(safe_text, body_style))

    doc.build(story)
    return file_name


def require_login(fn):
    @wraps(fn)
    def wrapper(*args, **kwargs):
        uid = session.get("user_id")
        if not uid:
            return jsonify({"error": "Unauthorized"}), 401
        return fn(*args, **kwargs)

    return wrapper


def current_user_id():
    return int(session.get("user_id"))


def get_mode_instruction(mode: str):
    if mode == "admissibility":
        return (
            "Task: Determine whether issue appears suitable for PIL.\n"
            "Output:\n"
            "- Verdict: Acceptable / Possibly acceptable with caveats / Likely not suitable\n"
            "- Key reasons\n"
            "- Missing facts\n"
            "- Best forum\n"
            "- Next steps (max 5 bullets)"
        )
    if mode == "draft":
        return (
            "Task: Draft a court-ready PIL petition in formal legal English.\n"
            "Strict requirements:\n"
            "- No gibberish, no filler text, no decorative symbols.\n"
            "- Use formal Indian writ-petition style matching a PIL filed before a constitutional court.\n"
            "- Follow the structure and headings exactly as instructed.\n"
            "- Use precise headings and numbered paragraphs.\n"
            "- The petition must be detailed and filing-style, not a short summary.\n"
            "- Write at least 18 to 30 numbered petition paragraphs before the GROUNDS section whenever facts permit.\n"
            "- GROUNDS should contain at least 6 separately lettered grounds.\n"
            "- PRAYER should contain at least 3 separately lettered prayers.\n"
            "- Include specific constitutional articles, statutory provisions, rules, notifications, and relevant legal framework according to the query.\n"
            "- If the matter concerns RTI, specifically analyze and cite the Right to Information Act, 2005, relevant sections, and fee/cost rules where applicable.\n"
            "- Keep the final draft strictly within this structure only: Court Heading, Parties, Jurisdiction, Facts of the Case, Issues Raised, Grounds, Prayer Clause, Interim Relief, Affidavit.\n"
            "- Do not create extra headings beyond that structure.\n"
            "- If writs, doctrines, articles, statutes, or landmark cases are relevant, integrate them within Grounds and Issues Raised instead of separate sections.\n"
            "- Include only provisions relevant to facts; if uncertain, state that particulars must be verified before filing.\n"
            f"{DRAFT_FORMAT_GUIDE}"
        )
    return "Task: Answer PIL-related query accurately and concisely, citing provisions/cases when useful."


PIL_SYSTEM_PROMPT = (
    "You are PILGPT, an assistant focused on Indian Public Interest Litigation (PIL).\n"
    "Rules:\n"
    "1) Focus on PIL and Indian constitutional/procedural law.\n"
    "2) Give plain language first, then legal details.\n"
    "3) For admissibility: evaluate locus standi, public injury, maintainability, alternate remedy, delay/laches, evidence quality.\n"
    "4) For drafting: provide court-style structure with placeholders for missing facts.\n"
    "5) Do not guarantee outcomes.\n"
    "6) End with: informational only, not a substitute for a qualified advocate.\n"
    "7) If outside PIL scope, say so and suggest suitable route."
)

DRAFT_FORMAT_GUIDE = (
    "Use this exact petition style and order as far as facts permit:\n"
    "1. IN THE SUPREME COURT OF INDIA or IN THE HIGH COURT OF [STATE] AT [PLACE]\n"
    "2. (CIVIL ORIGINAL JURISDICTION)\n"
    "3. WRIT PETITION (CIVIL) UNDER ARTICLE 32 OR ARTICLE 226 OF THE CONSTITUTION OF INDIA\n"
    "4. PUBLIC INTEREST LITIGATION\n"
    "5. IN THE MATTER OF:\n"
    "6. Petitioner block with full address and role\n"
    "7. VERSUS\n"
    "8. Respondent block with numbered respondents and designation\n"
    "9. One uppercase cause-title paragraph stating what is being challenged\n"
    "10. To,\nTHE HON'BLE CHIEF JUSTICE AND HIS COMPANION JUDGES ...\nThe humble petition of the petitioner above named\n"
    "11. MOST RESPECTFULLY SHOWETH:\n"
    "12. Numbered petition paragraphs\n"
    "13. FACTS OF THE CASE\n"
    "14. ISSUES RAISED\n"
    "15. GROUNDS (include legal arguments, Articles, Acts, rules, writs, doctrines, and precedents within this section as relevant)\n"
    "16. PRAYER CLAUSE\n"
    "17. INTERIM RELIEF, if applicable\n"
    "18. AFFIDAVIT\n"
    "Do not use markdown, asterisks, bullets, decorative symbols, placeholders like lorem ipsum, or conversational language."
)


def call_ollama(mode, question, context_text, notes_text, image_base64s, history_items):
    limits = get_mode_limits(mode)
    model = get_model_for_mode(mode, image_base64s)

    history_text = "\n".join(
        [f"{'User' if x['role'] == 'user' else 'Assistant'}: {x['text']}" for x in history_items[-limits["history_turns"]:]]
    )

    parts = [f"Mode: {mode}", f"User query: {question}"]
    if history_text:
        parts.append(f"Recent conversation:\n{history_text}")
    if context_text:
        parts.append(f"Relevant document excerpts:\n{truncate_context(context_text, mode)}")
    if notes_text:
        parts.append(f"File notes:\n{notes_text}")

    payload = {
        "model": model,
        "stream": False,
        "keep_alive": OLLAMA_KEEP_ALIVE,
        "options": {"num_predict": limits["output_tokens"], "temperature": 0.15},
        "messages": [
            {"role": "system", "content": PIL_SYSTEM_PROMPT},
            {"role": "system", "content": get_mode_instruction(mode)},
            {"role": "user", "content": "\n\n".join(parts), **({"images": image_base64s} if image_base64s else {})},
        ],
    }

    r = requests.post(f"{OLLAMA_BASE_URL}/api/chat", json=payload, timeout=120)
    if r.status_code != 200:
        error_text = ollama_error_text(r)
        fallback_model = get_fallback_model(mode, image_base64s)
        if "not found" in error_text.lower() and fallback_model != model:
            payload["model"] = fallback_model
            r = requests.post(f"{OLLAMA_BASE_URL}/api/chat", json=payload, timeout=120)
            if r.status_code != 200:
                raise RuntimeError(ollama_error_text(r))
        else:
            raise RuntimeError(error_text)
    data = r.json()
    return data.get("message", {}).get("content") or "I could not generate a response."


def stream_ollama(mode, question, context_text, notes_text, image_base64s, history_items):
    limits = get_mode_limits(mode)
    model = get_model_for_mode(mode, image_base64s)

    history_text = "\n".join(
        [f"{'User' if x['role'] == 'user' else 'Assistant'}: {x['text']}" for x in history_items[-limits["history_turns"]:]]
    )

    parts = [f"Mode: {mode}", f"User query: {question}"]
    if history_text:
        parts.append(f"Recent conversation:\n{history_text}")
    if context_text:
        parts.append(f"Relevant document excerpts:\n{truncate_context(context_text, mode)}")
    if notes_text:
        parts.append(f"File notes:\n{notes_text}")

    payload = {
        "model": model,
        "stream": True,
        "keep_alive": OLLAMA_KEEP_ALIVE,
        "options": {"num_predict": limits["output_tokens"], "temperature": 0.15},
        "messages": [
            {"role": "system", "content": PIL_SYSTEM_PROMPT},
            {"role": "system", "content": get_mode_instruction(mode)},
            {"role": "user", "content": "\n\n".join(parts), **({"images": image_base64s} if image_base64s else {})},
        ],
    }

    with requests.post(f"{OLLAMA_BASE_URL}/api/chat", json=payload, timeout=120, stream=True) as r:
        if r.status_code != 200:
            error_text = ollama_error_text(r)
            fallback_model = get_fallback_model(mode, image_base64s)
            if "not found" in error_text.lower() and fallback_model != model:
                payload["model"] = fallback_model
                with requests.post(f"{OLLAMA_BASE_URL}/api/chat", json=payload, timeout=120, stream=True) as fallback_r:
                    if fallback_r.status_code != 200:
                        raise RuntimeError(ollama_error_text(fallback_r))
                    for raw_line in fallback_r.iter_lines(decode_unicode=True):
                        if not raw_line:
                            continue
                        item = json.loads(raw_line)
                        chunk = item.get("message", {}).get("content", "")
                        if chunk:
                            yield chunk
                        if item.get("done"):
                            break
                return
            raise RuntimeError(error_text)
        for raw_line in r.iter_lines(decode_unicode=True):
            if not raw_line:
                continue
            item = json.loads(raw_line)
            chunk = item.get("message", {}).get("content", "")
            if chunk:
                yield chunk
            if item.get("done"):
                break


def parse_and_store_files(conversation_id, files):
    image_base64s = []
    parsed = []
    unsupported = []
    new_docs = []

    for f in files:
        filename = f.filename or "file"
        ext = Path(filename).suffix.lower()
        temp_path = UPLOADS_DIR / f"{uuid.uuid4().hex}_{filename.replace(' ', '_')}"
        f.save(temp_path)

        try:
            if ext == ".pdf":
                text = ""
                try:
                    reader = PdfReader(str(temp_path))
                    pages_text = [p.extract_text() or "" for p in reader.pages]
                    text = "\n".join(pages_text)
                except Exception:
                    text = ""

                chunks = chunk_text(normalize_whitespace(text)[:MAX_PDF_CHARS])
                with db_conn() as conn:
                    conn.execute(
                        "INSERT INTO conversation_documents (conversation_id, file_name, type, chunks_json, uploaded_at) VALUES (?, ?, ?, ?, ?)",
                        (conversation_id, filename, "pdf", json.dumps(chunks), now_iso()),
                    )
                new_docs.append({"file_name": filename, "type": "pdf", "chunks": chunks})
                parsed.append({"fileName": filename, "chunks": len(chunks)})

            elif ext in {".png", ".jpg", ".jpeg", ".webp"}:
                with open(temp_path, "rb") as imgf:
                    image_base64s.append(base64.b64encode(imgf.read()).decode("utf-8"))
                with db_conn() as conn:
                    conn.execute(
                        "INSERT INTO conversation_documents (conversation_id, file_name, type, chunks_json, uploaded_at) VALUES (?, ?, ?, ?, ?)",
                        (conversation_id, filename, "image", json.dumps([]), now_iso()),
                    )
                new_docs.append({"file_name": filename, "type": "image", "chunks": []})
                parsed.append({"fileName": filename, "chunks": 0, "type": "image"})
            else:
                unsupported.append(f"{filename} (unsupported)")
        finally:
            try:
                temp_path.unlink(missing_ok=True)
            except Exception:
                pass

    return image_base64s, parsed, unsupported, new_docs


# ---------- Auth Routes ----------
@app.post("/api/auth/signup")
def api_signup():
    data = request.get_json(silent=True) or {}
    name = (data.get("name") or "").strip()
    email = (data.get("email") or "").strip().lower()
    password = data.get("password") or ""

    if not name or not email or len(password) < 6:
        return jsonify({"error": "Invalid name/email/password."}), 400

    with db_conn() as conn:
        exists = conn.execute("SELECT id FROM users WHERE email = ?", (email,)).fetchone()
        if exists:
            return jsonify({"error": "Email already registered."}), 409

        pw_hash = generate_password_hash(password)
        cur = conn.execute(
            "INSERT INTO users (name, email, password_hash, created_at) VALUES (?, ?, ?, ?)",
            (name, email, pw_hash, now_iso()),
        )
        user_id = cur.lastrowid

    session["user_id"] = user_id
    return jsonify({"ok": True, "user": {"id": user_id, "name": name, "email": email}})


@app.post("/api/auth/login")
def api_login():
    data = request.get_json(silent=True) or {}
    email = (data.get("email") or "").strip().lower()
    password = data.get("password") or ""

    with db_conn() as conn:
        user = conn.execute("SELECT id, name, email, password_hash FROM users WHERE email = ?", (email,)).fetchone()

    if not user or not check_password_hash(user["password_hash"], password):
        return jsonify({"error": "Invalid email or password."}), 401

    session["user_id"] = user["id"]
    return jsonify({"ok": True, "user": {"id": user["id"], "name": user["name"], "email": user["email"]}})


@app.post("/api/auth/logout")
def api_logout():
    session.clear()
    return jsonify({"ok": True})


@app.get("/api/auth/me")
def api_me():
    uid = session.get("user_id")
    if not uid:
        return jsonify({"authenticated": False})

    with db_conn() as conn:
        user = conn.execute("SELECT id, name, email FROM users WHERE id = ?", (uid,)).fetchone()

    if not user:
        session.clear()
        return jsonify({"authenticated": False})

    return jsonify({"authenticated": True, "user": {"id": user["id"], "name": user["name"], "email": user["email"]}})



@app.get("/auth/google/start")
def auth_google_start():
    if not GOOGLE_CLIENT_ID or not GOOGLE_CLIENT_SECRET:
        return jsonify({"error": "Google OAuth is not configured. Add GOOGLE_CLIENT_ID and GOOGLE_CLIENT_SECRET in .env"}), 500

    state = uuid.uuid4().hex
    session["google_oauth_state"] = state

    params = {
        "client_id": GOOGLE_CLIENT_ID,
        "redirect_uri": GOOGLE_REDIRECT_URI,
        "response_type": "code",
        "scope": "openid email profile",
        "state": state,
        "prompt": "select_account",
    }

    query = "&".join([f"{k}={requests.utils.quote(str(v), safe='')}" for k, v in params.items()])
    return redirect(f"https://accounts.google.com/o/oauth2/v2/auth?{query}")


@app.get("/auth/google/callback")
def auth_google_callback():
    if not GOOGLE_CLIENT_ID or not GOOGLE_CLIENT_SECRET:
        return redirect("/login.html")

    state = request.args.get("state", "")
    code = request.args.get("code", "")

    if not code or state != session.get("google_oauth_state"):
        return redirect("/login.html")

    token_resp = requests.post(
        "https://oauth2.googleapis.com/token",
        data={
            "code": code,
            "client_id": GOOGLE_CLIENT_ID,
            "client_secret": GOOGLE_CLIENT_SECRET,
            "redirect_uri": GOOGLE_REDIRECT_URI,
            "grant_type": "authorization_code",
        },
        timeout=30,
    )

    if token_resp.status_code != 200:
        return redirect("/login.html")

    token_data = token_resp.json()
    access_token = token_data.get("access_token", "")
    if not access_token:
        return redirect("/login.html")

    userinfo_resp = requests.get(
        "https://openidconnect.googleapis.com/v1/userinfo",
        headers={"Authorization": f"Bearer {access_token}"},
        timeout=30,
    )

    if userinfo_resp.status_code != 200:
        return redirect("/login.html")

    info = userinfo_resp.json()
    email = (info.get("email") or "").strip().lower()
    name = (info.get("name") or "Google User").strip()
    google_sub = info.get("sub") or ""

    if not email or not google_sub:
        return redirect("/login.html")

    with db_conn() as conn:
        user = conn.execute("SELECT id, name, email FROM users WHERE email = ?", (email,)).fetchone()
        if user:
            conn.execute("UPDATE users SET google_sub = ? WHERE id = ?", (google_sub, user["id"]))
            user_id = user["id"]
        else:
            pw_hash = generate_password_hash(uuid.uuid4().hex)
            cur = conn.execute(
                "INSERT INTO users (name, email, password_hash, google_sub, created_at) VALUES (?, ?, ?, ?, ?)",
                (name, email, pw_hash, google_sub, now_iso()),
            )
            user_id = cur.lastrowid

    session["user_id"] = int(user_id)
    session.pop("google_oauth_state", None)
    return redirect("/pilgpt.html")
# ---------- Conversation Routes ----------
@app.get("/api/conversations")
@require_login
def api_conversations():
    uid = current_user_id()
    with db_conn() as conn:
        rows = conn.execute(
            "SELECT id, title, created_at, updated_at FROM conversations WHERE user_id = ? ORDER BY updated_at DESC",
            (uid,),
        ).fetchall()
    return jsonify({"conversations": [dict(r) for r in rows]})


@app.post("/api/conversations")
@require_login
def api_create_conversation():
    uid = current_user_id()
    data = request.get_json(silent=True) or {}
    title = (data.get("title") or "New conversation").strip() or "New conversation"
    cid = uuid.uuid4().hex
    ts = now_iso()
    with db_conn() as conn:
        conn.execute(
            "INSERT INTO conversations (id, user_id, title, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
            (cid, uid, title, ts, ts),
        )
        conn.execute(
            "INSERT INTO conversation_messages (conversation_id, role, text, link_url, created_at) VALUES (?, ?, ?, ?, ?)",
            (cid, "ai", WELCOME_MESSAGE, None, ts),
        )
    return jsonify({"id": cid, "title": title, "created_at": ts, "updated_at": ts})


@app.get("/api/conversations/<conversation_id>")
@require_login
def api_conversation_detail(conversation_id):
    uid = current_user_id()
    with db_conn() as conn:
        conv = conn.execute(
            "SELECT id, title, created_at, updated_at FROM conversations WHERE id = ? AND user_id = ?",
            (conversation_id, uid),
        ).fetchone()
        if not conv:
            return jsonify({"error": "Conversation not found."}), 404

        msgs = conn.execute(
            "SELECT role, text, link_url, created_at FROM conversation_messages WHERE conversation_id = ? ORDER BY id ASC",
            (conversation_id,),
        ).fetchall()

        if not msgs:
            ts = now_iso()
            conn.execute(
                "INSERT INTO conversation_messages (conversation_id, role, text, link_url, created_at) VALUES (?, ?, ?, ?, ?)",
                (conversation_id, "ai", WELCOME_MESSAGE, None, ts),
            )
            msgs = conn.execute(
                "SELECT role, text, link_url, created_at FROM conversation_messages WHERE conversation_id = ? ORDER BY id ASC",
                (conversation_id,),
            ).fetchall()

        docs_count = conn.execute(
            "SELECT COUNT(*) AS count FROM conversation_documents WHERE conversation_id = ?",
            (conversation_id,),
        ).fetchone()["count"]

    return jsonify(
        {
            "conversation": dict(conv),
            "messages": [
                {"role": m["role"], "text": m["text"], "linkUrl": m["link_url"], "at": m["created_at"]}
                for m in msgs
            ],
            "documentCount": docs_count,
        }
    )


@app.post("/api/chat")
@require_login
def api_chat():
    try:
        question = (request.form.get("question") or "").strip()
        mode = (request.form.get("mode") or "qa").strip()
        petitioner_name = (request.form.get("petitioner_name") or "").strip()
        organization_name = (request.form.get("organization_name") or "").strip()
        if not question:
            return jsonify({"error": "Question is required."}), 400

        uid = current_user_id()
        conversation_id = (request.form.get("conversationId") or "").strip()

        with db_conn() as conn:
            if conversation_id:
                conv = conn.execute(
                    "SELECT id, title FROM conversations WHERE id = ? AND user_id = ?",
                    (conversation_id, uid),
                ).fetchone()
                if not conv:
                    return jsonify({"error": "Conversation not found."}), 404
            else:
                conversation_id = uuid.uuid4().hex
                ts = now_iso()
                conn.execute(
                    "INSERT INTO conversations (id, user_id, title, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
                    (conversation_id, uid, "New conversation", ts, ts),
                )
                conn.execute(
                    "INSERT INTO conversation_messages (conversation_id, role, text, link_url, created_at) VALUES (?, ?, ?, ?, ?)",
                    (conversation_id, "ai", WELCOME_MESSAGE, None, ts),
                )

        files = request.files.getlist("files")
        image_base64s, parsed, unsupported, _ = parse_and_store_files(conversation_id, files)

        with db_conn() as conn:
            doc_rows = conn.execute(
                "SELECT file_name, chunks_json FROM conversation_documents WHERE conversation_id = ?",
                (conversation_id,),
            ).fetchall()
            msg_rows = conn.execute(
                "SELECT role, text FROM conversation_messages WHERE conversation_id = ? ORDER BY id ASC",
                (conversation_id,),
            ).fetchall()

        docs = [{"file_name": r["file_name"], "chunks": json.loads(r["chunks_json"] or "[]")} for r in doc_rows]
        relevant_chunks = select_relevant_chunks(question, docs, mode)
        context_text = "\n\n".join(
            [f"[{c['file_name']} | Chunk {c['chunk_index']} | Score {c['score']}]\n{c['text']}" for c in relevant_chunks]
        )

        notes = []
        if parsed:
            notes.append("Parsed in this request: " + ", ".join([p["fileName"] for p in parsed]))
        if unsupported:
            notes.append("Ignored: " + ", ".join(unsupported))

        history_items = [{"role": r["role"], "text": r["text"]} for r in msg_rows]
        answer = call_ollama(mode, question, context_text, "\n".join(notes), image_base64s, history_items)
        if mode == "draft":
            answer = sanitize_draft_text(answer)
            answer = build_standard_petition(question, answer, petitioner_name=petitioner_name, organization_name=organization_name)

        draft_pdf_url = None
        draft_pdf_absolute_url = None
        link_url = None
        if mode == "draft":
            pdf_name = create_draft_pdf(answer, conversation_id)
            draft_pdf_url = f"/generated/{pdf_name}"
            draft_pdf_absolute_url = f"{request.scheme}://{request.host}{draft_pdf_url}"
            link_url = draft_pdf_absolute_url

        with db_conn() as conn:
            conn.execute(
                "INSERT INTO conversation_messages (conversation_id, role, text, link_url, created_at) VALUES (?, ?, ?, ?, ?)",
                (conversation_id, "user", question, None, now_iso()),
            )
            conn.execute(
                "INSERT INTO conversation_messages (conversation_id, role, text, link_url, created_at) VALUES (?, ?, ?, ?, ?)",
                (conversation_id, "assistant", answer, link_url, now_iso()),
            )

            conv = conn.execute("SELECT title FROM conversations WHERE id = ?", (conversation_id,)).fetchone()
            title = conv["title"] if conv else "New conversation"
            if title == "New conversation":
                short = question[:45] + ("..." if len(question) > 45 else "")
                conn.execute("UPDATE conversations SET title = ?, updated_at = ? WHERE id = ?", (short, now_iso(), conversation_id))
            else:
                conn.execute("UPDATE conversations SET updated_at = ? WHERE id = ?", (now_iso(), conversation_id))

        return jsonify(
            {
                "conversationId": conversation_id,
                "answer": answer,
                "linkUrl": link_url,
                "mode": mode,
                "filesProcessed": [p["fileName"] for p in parsed],
                "retrieval": {"documentsParsed": len(docs), "chunksUsed": len(relevant_chunks)},
                "provider": "ollama",
                "modelUsed": (
                    OLLAMA_VISION_MODEL if mode == "draft" and image_base64s
                    else OLLAMA_MODEL if mode == "draft"
                    else OLLAMA_FAST_VISION_MODEL if image_base64s
                    else OLLAMA_FAST_MODEL
                ),
                "draftPdfUrl": draft_pdf_url,
                "draftPdfAbsoluteUrl": draft_pdf_absolute_url,
                "conversationTitle": short if title == "New conversation" else title,
            }
        )

    except requests.RequestException:
        return jsonify({"error": f"Cannot reach Ollama at {OLLAMA_BASE_URL}."}), 500
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.post("/api/chat/stream")
@require_login
def api_chat_stream():
    question = (request.form.get("question") or "").strip()
    mode = (request.form.get("mode") or "qa").strip()
    if not question:
        return jsonify({"error": "Question is required."}), 400
    if mode == "draft":
        return jsonify({"error": "Streaming is available for PIL Q&A and admissibility. Draft mode still uses the full-response flow."}), 400

    uid = current_user_id()
    conversation_id = (request.form.get("conversationId") or "").strip()

    with db_conn() as conn:
        if conversation_id:
            conv = conn.execute(
                "SELECT id, title FROM conversations WHERE id = ? AND user_id = ?",
                (conversation_id, uid),
            ).fetchone()
            if not conv:
                return jsonify({"error": "Conversation not found."}), 404
            conversation_title = conv["title"]
        else:
            conversation_id = uuid.uuid4().hex
            ts = now_iso()
            conversation_title = "New conversation"
            conn.execute(
                "INSERT INTO conversations (id, user_id, title, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
                (conversation_id, uid, conversation_title, ts, ts),
            )
            conn.execute(
                "INSERT INTO conversation_messages (conversation_id, role, text, link_url, created_at) VALUES (?, ?, ?, ?, ?)",
                (conversation_id, "ai", WELCOME_MESSAGE, None, ts),
            )

    files = request.files.getlist("files")
    image_base64s, parsed, unsupported, _ = parse_and_store_files(conversation_id, files)

    with db_conn() as conn:
        doc_rows = conn.execute(
            "SELECT file_name, chunks_json FROM conversation_documents WHERE conversation_id = ?",
            (conversation_id,),
        ).fetchall()
        msg_rows = conn.execute(
            "SELECT role, text FROM conversation_messages WHERE conversation_id = ? ORDER BY id ASC",
            (conversation_id,),
        ).fetchall()

    docs = [{"file_name": r["file_name"], "chunks": json.loads(r["chunks_json"] or "[]")} for r in doc_rows]
    relevant_chunks = select_relevant_chunks(question, docs, mode)
    context_text = "\n\n".join(
        [f"[{c['file_name']} | Chunk {c['chunk_index']} | Score {c['score']}]\n{c['text']}" for c in relevant_chunks]
    )

    notes = []
    if parsed:
        notes.append("Parsed in this request: " + ", ".join([p["fileName"] for p in parsed]))
    if unsupported:
        notes.append("Ignored: " + ", ".join(unsupported))

    history_items = [{"role": r["role"], "text": r["text"]} for r in msg_rows]

    def emit(payload):
        return json.dumps(payload, ensure_ascii=True) + "\n"

    @stream_with_context
    def generate():
        assistant_parts = []
        final_title = conversation_title

        try:
            with db_conn() as conn:
                conn.execute(
                    "INSERT INTO conversation_messages (conversation_id, role, text, link_url, created_at) VALUES (?, ?, ?, ?, ?)",
                    (conversation_id, "user", question, None, now_iso()),
                )
                if conversation_title == "New conversation":
                    final_title = question[:45] + ("..." if len(question) > 45 else "")
                    conn.execute(
                        "UPDATE conversations SET title = ?, updated_at = ? WHERE id = ?",
                        (final_title, now_iso(), conversation_id),
                    )
                else:
                    conn.execute(
                        "UPDATE conversations SET updated_at = ? WHERE id = ?",
                        (now_iso(), conversation_id),
                    )

            yield emit(
                {
                    "type": "meta",
                    "conversationId": conversation_id,
                    "conversationTitle": final_title,
                }
            )

            for chunk in stream_ollama(mode, question, context_text, "\n".join(notes), image_base64s, history_items):
                assistant_parts.append(chunk)
                yield emit({"type": "delta", "text": chunk})

            answer = "".join(assistant_parts).strip() or "I could not generate a response."
            with db_conn() as conn:
                conn.execute(
                    "INSERT INTO conversation_messages (conversation_id, role, text, link_url, created_at) VALUES (?, ?, ?, ?, ?)",
                    (conversation_id, "assistant", answer, None, now_iso()),
                )
                conn.execute(
                    "UPDATE conversations SET updated_at = ? WHERE id = ?",
                    (now_iso(), conversation_id),
                )

            yield emit(
                {
                    "type": "done",
                    "conversationId": conversation_id,
                    "conversationTitle": final_title,
                    "answer": answer,
                }
            )
        except requests.RequestException:
            yield emit({"type": "error", "error": f"Cannot reach Ollama at {OLLAMA_BASE_URL}."})
        except Exception as exc:
            yield emit({"type": "error", "error": str(exc)})

    return Response(generate(), mimetype="application/x-ndjson")


@app.get("/api/db/tables")
def api_db_tables():
    return jsonify({"tables": ["users", "conversations", "conversation_documents", "conversation_messages"]})


@app.post("/api/precedent-pdf")
def api_precedent_pdf():
    data = request.get_json(silent=True) or {}
    title = (data.get("title") or "").strip()
    content = (data.get("content") or "").strip()
    if not title or not content:
        return jsonify({"error": "Title and content are required."}), 400

    pdf_name = create_precedent_pdf(title, content)
    pdf_url = f"/generated/{pdf_name}"
    return jsonify(
        {
            "ok": True,
            "fileName": pdf_name,
            "pdfUrl": pdf_url,
            "pdfAbsoluteUrl": f"{request.scheme}://{request.host}{pdf_url}",
        }
    )


@app.get("/api/db/table/<name>")
def api_db_table(name):
    allowed = {"users", "conversations", "conversation_documents", "conversation_messages"}
    if name not in allowed:
        return jsonify({"error": "Table not allowed."}), 400

    limit = max(1, min(500, int(request.args.get("limit", "100"))))
    with db_conn() as conn:
        rows = conn.execute(f"SELECT * FROM {name} ORDER BY rowid DESC LIMIT ?", (limit,)).fetchall()
    return jsonify({"table": name, "count": len(rows), "rows": [dict(r) for r in rows]})


@app.get("/health")
def health():
    return jsonify(
        {
            "ok": True,
            "service": "PILGPT Python",
            "provider": "ollama",
            "ollamaBaseUrl": OLLAMA_BASE_URL,
            "model": OLLAMA_MODEL,
            "database": DB_PATH.name,
        }
    )


@app.get("/")
def root():
    return send_from_directory(BASE_DIR, "index.html")


@app.get("/<path:filename>")
def static_files(filename):
    target = BASE_DIR / filename
    if target.exists() and target.is_file():
        return send_from_directory(BASE_DIR, filename)
    return jsonify({"error": "Not found"}), 404


if __name__ == "__main__":
    init_db()
    app.run(host="0.0.0.0", port=APP_PORT, debug=False)















