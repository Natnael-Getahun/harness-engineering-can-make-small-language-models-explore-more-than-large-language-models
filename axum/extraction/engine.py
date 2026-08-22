"""
LLM-based move extraction engine.

Matches the benchmark's extraction methodology:
1. Build prompt with dataset context + full taxonomy + category-subcategory rules
2. Send code to LLM for extraction
3. Parse JSON response into ExtractedMove objects
4. Verify spans against source code
5. Deduplicate within-source moves

Mirrors the benchmark repo at internal/extraction/prompt.go.
"""
import json
import re
import os
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, asdict


@dataclass
class ExtractedMove:
    """A move extracted from agent code, matching the benchmark's ExtractedMove."""
    category: str
    subcategory: Optional[str]
    move_label: str
    evidence_span: str
    is_plot: bool = False
    dataset_context: str = "primary"  # "primary" | "supporting" | "background"
    dataset_mention: str = ""
    span_verified: bool = True


# Prompt building (mirrors benchmark's BuildPrompt)

def build_extraction_prompt(
    dataset_name: str,
    dataset_description: str,
    aliases: List[str],
    taxonomy_version: int,
    code_text: str,
    chunk_note: str = "",
) -> str:
    """Build the LLM extraction prompt, mirroring the benchmark's prompt.go."""
    from axum.taxonomy.move_schema import LEVEL1_CATEGORIES, SUBCATEGORIES

    parts = []

    parts.append(
        "You are an analytical move extractor. You are given Python code from an\n"
        "AI agent that analyzed a specific dataset. Your job is to identify every\n"
        "analytical move the agent performed on this data.\n"
    )

    parts.append("DATASET CONTEXT:")
    parts.append(f"The target dataset is: {dataset_name} ({dataset_description})")
    if aliases:
        parts.append(f"Also known as: {', '.join(aliases)}")
    parts.append("")

    parts.append(f"MOVE TAXONOMY (v{taxonomy_version}):")
    parts.append("Each move is classified into a Level 1 category and a Level 2 subcategory.")
    parts.append("You MUST pick a subcategory from the list below. If none fits, use null.")
    parts.append("Do NOT invent new subcategory names.\n")

    for cat_label in LEVEL1_CATEGORIES:
        cat_subs = SUBCATEGORIES.get(cat_label, [])
        if cat_subs:
            parts.append(f"- {cat_label}:")
            for sub_label, sub_name in cat_subs:
                parts.append(f"    * {sub_label}: {sub_name}")
        else:
            parts.append(f"- {cat_label}:")
    parts.append("")

    parts.append("INSTRUCTIONS:")
    parts.append("- Identify every analytical move the agent performed on the target dataset.")
    parts.append("- A single code block can contain multiple moves. Return ALL of them.")
    parts.append("- For each move, provide:")
    parts.append("  1. category: one of the Level 1 categories listed above")
    parts.append("  2. subcategory: a Level 2 subcategory from the list above, or null")
    parts.append("     You MUST pick from the listed subcategories. Do NOT invent new ones.")
    parts.append("     If none of the listed subcategories fits, return null for subcategory.")
    parts.append("  3. move_label: a short description of the specific action")
    parts.append('     (e.g., "imputed missing Age values using median grouped by Pclass")')
    parts.append("  4. evidence_span: the EXACT verbatim code lines that evidence")
    parts.append("     this move. Copy the text character-for-character from the source.")
    parts.append("     Copy, do not summarize.")
    parts.append("  5. is_plot: true if the move creates a visualization\n")

    parts.append("CATEGORY-SUBCATEGORY RULES (follow strictly):")
    parts.append("- A confusion matrix is ALWAYS model_evaluation/confusion_matrix.")
    parts.append("- A correlation heatmap is ALWAYS eda/correlation_examination.")
    parts.append("- A training/validation loss curve is ALWAYS model_evaluation/training_curves.")
    parts.append("- A distribution plot (histogram, density, boxplot) is ALWAYS eda/distribution_analysis.")
    parts.append("- A scatter plot of variables is ALWAYS eda/correlation_examination or eda/scatter_matrix.")
    parts.append("- Summary statistics (describe(), summary()) is ALWAYS eda/summary_statistics.")
    parts.append("- Checking DataFrame shape is ALWAYS descriptive_statistics/shape_inspection.")
    parts.append("- Listing column names is ALWAYS eda/column_inspection.")
    parts.append("- Previewing data with head()/tail() is ALWAYS eda/data_preview.")
    parts.append("- Dropping/selecting columns is ALWAYS data_transformation/column_selection.")
    parts.append("- Removing duplicates is ALWAYS data_transformation/duplicate_removal.")
    parts.append("- Separating target from features is ALWAYS data_transformation/target_separation.")
    parts.append("- A train/test split is ALWAYS model_training/train_test_split.")
    parts.append("- Library imports (import pandas, import numpy) are ALWAYS environment/library_import.")
    parts.append("- Do NOT assign a subcategory to a different Level 1 category than its")
    parts.append("  natural parent. A confusion matrix is never data_loading or environment.\n")

    # Exclusion rules
    parts.append("EXCLUSION RULES:")
    parts.append("- Do NOT report section headers, empty cells, or code structure.")
    parts.append("- Only report analytical moves.")
    parts.append("- Do NOT report 'No code provided' or 'Dataset description' as moves.")
    parts.append("- Only report moves performed ON the target dataset.\n")

    parts.append("- If the code creates any plot, chart, graph, or figure, set is_plot")
    parts.append("  to true. The category should reflect the analytical purpose of the plot,")
    parts.append("  not the fact that it is a plot. Describe the specific plot in move_label.\n")

    parts.append(f"SOURCE CODE{chunk_note}:")
    parts.append("---")
    parts.append(code_text)
    parts.append("---\n")

    parts.append("Return your answer as JSON:")
    parts.append("{")
    parts.append('  "moves": [')
    parts.append("    {")
    parts.append('      "category": "...",')
    parts.append('      "subcategory": "..." | null,')
    parts.append('      "move_label": "...",')
    parts.append('      "evidence_span": "...",')
    parts.append('      "is_plot": true | false')
    parts.append("    }")
    parts.append("  ]")
    parts.append("}")

    return "\n".join(parts)


# Response parsing (mirrors benchmark's parse.go)

def parse_extraction_response(raw: str) -> List[ExtractedMove]:
    """Parse the raw LLM output into a list of ExtractedMove objects.

    Handles common LLM formatting issues (mirrors benchmark's ParseExtractionResponse):
    - Leading/trailing text outside JSON
    - Trailing commas
    - Single quotes
    - Unescaped newlines
    """
    raw = raw.strip()
    if not raw:
        return []

    # Find first '{' and last '}' to strip anything outside
    start = raw.find("{")
    end = raw.rfind("}")
    if start == -1 or end == -1 or end < start:
        return []

    json_str = raw[start:end + 1]

    # Fix trailing commas
    json_str = re.sub(r",\s*([}\]])", r"\1", json_str)

    # Fix single quotes (heuristic: only if looks like single-quoted JSON)
    if "{'" in json_str or "['" in json_str or ": '" in json_str:
        if '"moves"' not in json_str and '"category"' not in json_str:
            json_str = json_str.replace("'", '"')

    # Remove control chars
    json_str = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", json_str)

    json_str = _fix_unescaped_newlines(json_str)

    try:
        data = json.loads(json_str)
    except json.JSONDecodeError:
        return []

    moves = []
    for m in data.get("moves", []):
        subcat = m.get("subcategory")
        if subcat and str(subcat).lower() in ("null", "none", ""):
            subcat = None

        moves.append(ExtractedMove(
            category=m.get("category", ""),
            subcategory=subcat,
            move_label=m.get("move_label", ""),
            evidence_span=m.get("evidence_span", ""),
            is_plot=bool(m.get("is_plot", False)),
        ))

    return moves


def _fix_unescaped_newlines(s: str) -> str:
    """Fix raw newlines inside JSON string values."""
    result = []
    in_string = False
    escaped = False

    for i, c in enumerate(s):
        if escaped:
            result.append(c)
            escaped = False
            continue

        if c == "\\" and in_string:
            result.append(c)
            escaped = True
            continue

        if c == '"':
            in_string = not in_string
            result.append(c)
            continue

        if in_string and c == "\n":
            result.append("\\n")
            continue
        if in_string and c == "\r":
            result.append("\\r")
            continue
        if in_string and c == "\t":
            result.append("\\t")
            continue

        result.append(c)

    return "".join(result)


# Span verification (mirrors benchmark's spanverify.go)

def verify_span(evidence_span: str, source_text: str) -> bool:
    """Check whether the evidence span appears in the source code.

    Mirrors the benchmark's VerifySpan:
    1. Exact match (after whitespace normalization)
    2. Fuzzy match: >=90% of span words appearing consecutively
    """
    if not evidence_span.strip() or not source_text.strip():
        return False

    normalized_span = _normalize_whitespace(evidence_span)
    normalized_text = _normalize_whitespace(source_text)

    if normalized_span in normalized_text:
        return True

    return _fuzzy_contains(normalized_text, normalized_span, 0.90)


def _normalize_whitespace(s: str) -> str:
    """Collapse whitespace, trim, lowercase."""
    s = s.replace("\f", " ")
    s = s.replace("-\n", "")  # Fix hyphenation
    return " ".join(s.lower().split())


def _fuzzy_contains(text: str, span: str, threshold: float) -> bool:
    """Check if >= threshold fraction of span words appear consecutively."""
    text_words = text.split()
    span_words = span.split()

    if not span_words:
        return False
    if len(span_words) > len(text_words):
        return _word_overlap(text_words, span_words) >= threshold

    span_len = len(span_words)
    best = 0.0

    for i in range(len(text_words) - span_len + 1):
        matches = sum(1 for j in range(span_len) if text_words[i + j] == span_words[j])
        frac = matches / span_len
        if frac > best:
            best = frac
        if frac >= threshold:
            return True

    return best >= threshold


def _word_overlap(text_words: List[str], span_words: List[str]) -> float:
    """Fraction of span_words that appear anywhere in text_words."""
    if not span_words:
        return 0.0
    text_set = set(text_words)
    matches = sum(1 for w in span_words if w in text_set)
    return matches / len(span_words)


# Within-source deduplication

def deduplicate_moves(moves: List[ExtractedMove]) -> List[ExtractedMove]:
    """Remove duplicate moves within the same source.

    Dedup key: category + subcategory + first 100 chars of evidence_span.
    (Mirrors benchmark's persistMoves dedup logic.)
    """
    seen = set()
    unique = []

    for mv in moves:
        sub = mv.subcategory or ""
        span_key = mv.evidence_span[:100] if mv.evidence_span else ""
        key = f"{mv.category.lower()}|{sub.lower()}|{span_key.strip().lower()}"

        if key not in seen:
            seen.add(key)
            unique.append(mv)

    return unique


# Full extraction pipeline

def extract_moves_from_code(
    code: str,
    dataset_name: str,
    dataset_description: str,
    aliases: List[str] = None,
    taxonomy_version: int = 1,
    llm_provider=None,
    model: str = "gemma4:31b-cloud",
) -> List[ExtractedMove]:
    """Extract moves from agent code using LLM + static pattern matching.

    Pipeline:
    1. Static pattern matching (first pass)
    2. LLM extraction (second pass, for moves static matching misses)
    3. Merge + deduplicate
    4. Verify spans
    5. Filter non-primary moves
    """
    from axum.taxonomy.move_schema import extract_moves_with_labels

    all_moves = []

    # 1. Static pattern matching
    static_moves = extract_moves_with_labels(code)
    for sm in static_moves:
        all_moves.append(ExtractedMove(
            category=sm["category"],
            subcategory=sm["subcategory"],
            move_label=f"Static match: {sm['match']}",
            evidence_span=sm["match"],
            is_plot=False,
        ))

    # 2. LLM extraction (if provider available)
    if llm_provider is not None:
        prompt = build_extraction_prompt(
            dataset_name=dataset_name,
            dataset_description=dataset_description,
            aliases=aliases or [],
            taxonomy_version=taxonomy_version,
            code_text=code,
        )

        try:
            response = llm_provider.complete(
                model=model,
                messages=[{"role": "user", "content": prompt}],
            )
            llm_moves = parse_extraction_response(response)
            all_moves.extend(llm_moves)
        except Exception as e:
            print(f"Warning: LLM extraction failed: {e}")

    # 3. Deduplicate
    all_moves = deduplicate_moves(all_moves)

    # 4. Verify spans
    for mv in all_moves:
        if mv.evidence_span:
            mv.span_verified = verify_span(mv.evidence_span, code)
        else:
            mv.span_verified = False

    # 5. Filter: only keep moves with verified spans or from static matching
    verified_moves = [m for m in all_moves if m.span_verified]

    return verified_moves
