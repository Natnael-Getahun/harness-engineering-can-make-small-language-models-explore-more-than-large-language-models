"""
Code extraction from CLI harness output.

The raw output from each CLI harness (Claude Code, Codex, OpenCode) is
stored in full in the cli_transcripts table. Code extraction then runs
on that stored output to populate code_executions and moves tables.

This two-step approach (store first, extract second) ensures nothing
is lost. If extraction misses a block, the raw transcript is always
available for re-extraction with an improved parser.

Supported CLI output formats:
  - Claude Code: fenced ```python blocks
  - Codex: fenced blocks + "executing" markers
  - OpenCode: fenced blocks + TUI artifacts
"""
import re
import os
from typing import List, Tuple


def extract_python_blocks(output: str) -> List[str]:
    """Extract ALL Python code blocks from CLI harness output.

    We'd rather over-extract than miss something.
    Multiple strategies are tried and deduplicated.

    Returns a list of code snippets (strings), in order of appearance.
    """
    blocks = []
    seen_spans = []  # track byte ranges to avoid duplicates

    def _is_duplicate(start: int, end: int) -> bool:
        for s, e in seen_spans:
            if start >= s and end <= e:
                return True
        return False

    def _add(code: str, start: int, end: int):
        code = code.strip()
        if not code or len(code) < 5:
            return
        if _is_duplicate(start, end):
            return
        seen_spans.append((start, end))
        blocks.append(code)

    # Strategy 0: delimited blocks from our prompt format. Tried first.
    # The prompt tells harnesses to print code between CODE_START/CODE_END markers.
    for m in re.finditer(r'#\s*=+\s*CODE_START\s*=+\s*\n(.*?)#\s*=+\s*CODE_END\s*=+', output, re.DOTALL):
        _add(m.group(1), m.start(), m.end())

    # Strategy 1: Fenced code blocks with python/py language tag
    for m in re.finditer(r'```(?:python|py)\s*\n(.*?)```', output, re.DOTALL):
        _add(m.group(1), m.start(), m.end())

    # Strategy 2: Fenced code blocks without language tag (look like Python)
    for m in re.finditer(r'```\s*\n(.*?)```', output, re.DOTALL):
        code = m.group(1)
        if _looks_like_python(code):
            _add(code, m.start(), m.end())

    # Strategy 3: Codex format, code after "executing" or tool markers
    # Codex shows code in its own format, sometimes without fences
    for m in re.finditer(
        r'(?:executing|running|python_exec)\s*:?\s*\n((?:[ \t]*[^\n]*\n)+?)(?=\n\n|\Z)',
        output, re.DOTALL | re.IGNORECASE
    ):
        code = m.group(1)
        if _looks_like_python(code):
            _add(code, m.start(), m.end())

    # Strategy 4: OpenCode format, code in > blocks or after "build" markers
    # OpenCode TUI may show code differently
    for m in re.finditer(r'>\s*(?:python|exec)\s*\n((?:[ \t]*[^\n]*\n)+?)(?=\n\n|\Z)',
                         output, re.DOTALL | re.IGNORECASE):
        code = m.group(1)
        if _looks_like_python(code):
            _add(code, m.start(), m.end())

    # Strategy 4b: bash-embedded Python, code inside bash -lc "python3 -c \"...\""
    # Codex and other tools run Python via bash commands. Extract the code.
    # Handles escaped quotes: python3 -c \"code\" and python3 -c 'code'
    for m in re.finditer(r'python3?\s+-c\s+(?:\\"(.*?)\\"|\'(.*?)\')', output, re.DOTALL):
        code = m.group(1) or m.group(2) or ""
        code = code.strip()
        code = code.replace('\\n', '\n').replace('\\"', '"').replace("\\'", "'").replace('\\\\', '\\')
        if _looks_like_python(code) and len(code) > 20:
            _add(code, m.start(), m.end())

    # Strategy 5: bare Python blocks, lines starting with import/from/def/etc.
    # Catch-all for code that isn't in any fenced block
    for m in re.finditer(
        r'(?:^|\n)((?:import |from \S+ import |def \w+|class \w+|if __name__|print\(|pd\.|np\.|plt\.|df\.|model\.|result\s*=)[^\n]*(?:\n(?:[ \t]+[^\n]*|[^\n]*))*)',
        output
    ):
        code = m.group(1)
        if _looks_like_python(code) and len(code) > 20:
            _add(code, m.start(), m.end())

    return blocks


def _looks_like_python(code: str) -> bool:
    """Heuristic: does this look like Python code, not prose?"""
    python_indicators = [
        'import ', 'from ', 'def ', 'print(', 'pd.', 'np.', 'plt.',
        'df.', 'sklearn.', 'scipy.', 'statsmodels', 'sns.',
        '.fit(', '.describe()', '.head(', '.read_csv(', '.corr(',
        '.groupby(', '.merge(', '.fillna(', '.dropna(',
        'if __name__', 'for ', 'while ', 'return ',
        'LinearRegression', 'stats.', 'sns.', 'matplotlib',
    ]
    matches = sum(1 for ind in python_indicators if ind in code)
    # Need at least 2 indicators to be confident it's Python, not prose
    # that happens to contain one keyword
    return matches >= 2


def _llm_extract_moves(code, dataset_name, dataset_description, aliases, taxonomy_version=1, model_tag=""):
    """LLM extraction wrapper. Uses a dedicated extraction model via OllamaProvider.

    Creates an OllamaProvider with the extraction model from model_config.
    This ensures the LLM fallback actually runs (previously it silently
    failed because llm_provider was always None).
    """
    from axum.extraction.engine import extract_moves_from_code
    from axum.model_config import get_extraction_model, get_model_config
    from axum.llm_provider import OllamaProvider
    import os

    extraction_model = get_extraction_model(model_tag) or model_tag or "gemma4:31b-cloud"
    extraction_cfg = get_model_config(extraction_model)

    provider = OllamaProvider(
        model=extraction_model,
        endpoint=os.environ.get("OLLAMA_ENDPOINT", "https://ollama.com"),
        api_key=os.environ.get("OLLAMA_API_KEY", ""),
        num_ctx=extraction_cfg.num_ctx,
        thinking_level=extraction_cfg.thinking_level,
        timeout=extraction_cfg.timeout,
    )

    return extract_moves_from_code(
        code=code,
        dataset_name=dataset_name,
        dataset_description=dataset_description,
        aliases=aliases,
        taxonomy_version=taxonomy_version,
        llm_provider=provider,
        model=extraction_model,
    )


def process_cli_output(
    raw_output: str,
    run_id: str,
    store,
    harness: str = "",
    daemon_id: str = "cli",
    dataset_id: str = "",
    model_tag: str = "",
) -> Tuple[List[str], List[str]]:
    """Extract code from stored raw output, store executions, and run move extraction.

    This is called AFTER the raw output has been stored in cli_transcripts.
    If extraction misses something, re-run this on the stored transcript.

    Returns (code_blocks, all_moves_detected).
    """
    from axum.taxonomy.move_schema import extract_moves_static
    from axum.run_matrix import DATASETS

    code_blocks = extract_python_blocks(raw_output)
    all_moves = []

    # Get dataset context for LLM extraction
    ds_info = DATASETS.get(dataset_id, {})
    ds_name = ds_info.get("name", dataset_id)
    ds_desc = ds_info.get("description", "")
    ds_aliases = [dataset_id]

    for i, code in enumerate(code_blocks):
        # Store code execution
        if store:
            exec_id = store.insert_code_execution(
                run_id=run_id,
                code_snippet=code,
                daemon_id=daemon_id,
                sequence_index=i,
                execution_status="success",
                stdout="",
                stderr="",
                execution_time_ms=0,
            )

            # Run static extraction first (fast, free)
            moves = extract_moves_static(code)
            for move_cat in moves:
                store.insert_move(
                    run_id=run_id,
                    move_category=move_cat,
                    daemon_id=daemon_id,
                    source_execution_id=exec_id,
                    extraction_method="static",
                    daemon_sequence_index=i,
                )
            all_moves.extend(moves)

            # LLM extraction as enhancement (richer move labels)
            if len(moves) < 2:  # only enhance if static found few moves
                try:
                    llm_moves = _llm_extract_moves(
                        code=code,
                        dataset_name=ds_name,
                        dataset_description=ds_desc,
                        aliases=ds_aliases,
                        taxonomy_version=1,
                        model_tag=model_tag,
                    )
                    for mv in llm_moves:
                        move_cat = f"{mv.category}/{mv.subcategory}" if mv.subcategory else mv.category
                        if move_cat not in moves:
                            store.insert_move(
                                run_id=run_id,
                                move_category=move_cat,
                                daemon_id=daemon_id,
                                source_execution_id=exec_id,
                                extraction_method="llm_extraction",
                                daemon_sequence_index=i,
                            )
                            all_moves.append(move_cat)
                except Exception:
                    pass  # static extraction already stored

    return code_blocks, all_moves


