"""
Notebook Cleanup Script — removes AI-generated-looking verbose comments
while preserving ALL code logic and cell structure.

Run with: "C:\Program Files\Python312\python.exe" cleanup_notebooks.py
"""
import json
import re
import os
import sys
import copy

NOTEBOOKS = [
    'ArvyaX_Notebook1_EDA_Preprocessing.ipynb',
    'ArvyaX_Notebook2_RoBERTa_Finetune.ipynb',
    'ArvyaX_Notebook3_Fusion_Model.ipynb',
    'ArvyaX_Notebook4_Decision_Engine.ipynb',
    'ArvyaX_Notebook5_Ablation_ErrorAnalysis.ipynb',
]


def is_ai_comment(line):
    """
    Detect lines that are purely AI-generated verbose comments.
    Returns True if the line should be REMOVED.
    Only targets standalone comment lines (starting with #).
    Never touches actual code.
    """
    stripped = line.strip()

    # Skip blank lines and actual code
    if not stripped.startswith('#'):
        return False

    # Keep section headers like "# Step 1 ..." or "# --- ..."
    # Keep short pragmatic comments (1-3 words after #)
    comment_text = stripped.lstrip('#').strip()

    # Remove decorative separator comments like "# ── ... ──"
    if re.match(r'^[\s\-─═~_*]+$', comment_text):
        return True

    # AI-style verbose narration patterns
    ai_patterns = [
        # Over-explained obvious things
        r'^Upload your CSV files to Drive first',
        r'^Expected filenames:',
        r'^If you have xlsx',
        r'^All packages are pre-installed',
        r'^Quick look at first \d+ rows',
        r'^Data types and null counts',
        r'^Null heatmap',
        r'^See where data is missing',
        r'^Check for empty strings',
        r'^Check how many',
        # "Let's do X" style
        r'^Let\'s\s',
        r'^Now let\'s\s',
        r'^Next,?\s+let\'s\s',
        r'^First,?\s+let\'s\s',
        # "We need to" style
        r'^We need to\s',
        r'^We want to\s',
        r'^We will\s',
        r'^We\'ll\s',
        # Overly explanatory
        r'^This (function|cell|block|section|step|code|script|notebook) (will|does|is|creates|builds|loads|saves|computes|generates|trains|evaluates|plots|shows|displays|prints|outputs|runs|handles|processes|performs|implements|defines|sets up)',
        r'^The (following|above|below|next) (code|cell|block|step|function)',
        r'^Here we (are|will|can|should|need)',
        r'^Now we (are|will|can|should|need)',
        r'^Below we',
        r'^Above we',
        # Step-by-step narration
        r'^Step \d+[a-z]?\s*[-–:]\s*.{30,}',
        # Redundant type annotations in comments
        r'^\w+ is (a|an|the) .{40,}',
        # Very long single-line explanations (>80 chars of comment text)
    ]

    for pat in ai_patterns:
        if re.search(pat, comment_text, re.IGNORECASE):
            return True

    # If comment text is extremely long (>100 chars), likely AI narration
    if len(comment_text) > 100:
        return True

    return False


def clean_code_cell(source_lines):
    """
    Clean a code cell's source lines.
    Remove AI-generated comments while keeping ALL actual code.
    """
    cleaned = []
    for line in source_lines:
        if is_ai_comment(line):
            continue
        cleaned.append(line)

    # Remove leading/trailing blank lines from cell
    while cleaned and cleaned[0].strip() == '':
        cleaned.pop(0)
    while cleaned and cleaned[-1].strip() == '':
        cleaned.pop()

    # Remove consecutive blank lines (keep max 1)
    final = []
    prev_blank = False
    for line in cleaned:
        is_blank = line.strip() == ''
        if is_blank and prev_blank:
            continue
        final.append(line)
        prev_blank = is_blank

    return final


def clean_markdown_cell(source_lines):
    """
    Clean markdown cells — remove excessive formatting and verbose text.
    Keep headers and essential descriptions.
    """
    cleaned = []
    prev_blank = False
    for line in source_lines:
        stripped = line.strip()

        # Remove excessive blank lines
        is_blank = stripped == ''
        if is_blank and prev_blank:
            continue

        cleaned.append(line)
        prev_blank = is_blank

    return cleaned


def clean_notebook(filepath):
    """Clean a single notebook file. Returns count of modified cells."""
    print(f"  Processing: {os.path.basename(filepath)}")

    with open(filepath, 'r', encoding='utf-8') as f:
        nb = json.load(f)

    modified = 0
    total_lines_removed = 0

    for i, cell in enumerate(nb.get('cells', [])):
        original = list(cell.get('source', []))

        if cell['cell_type'] == 'code':
            cell['source'] = clean_code_cell(original)
        elif cell['cell_type'] == 'markdown':
            cell['source'] = clean_markdown_cell(original)

        if cell['source'] != original:
            removed = len(original) - len(cell['source'])
            total_lines_removed += removed
            modified += 1

    # Write back
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(nb, f, ensure_ascii=False)

    print(f"    -> {modified} cells modified, {total_lines_removed} comment lines removed")
    return modified


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    print("=== ArvyaX Notebook Cleanup ===\n")

    total_modified = 0
    for nb_name in NOTEBOOKS:
        path = os.path.join(base_dir, nb_name)
        if not os.path.exists(path):
            print(f"  [SKIP] {nb_name} — not found")
            continue
        total_modified += clean_notebook(path)

    print(f"\nDone. Total cells modified across all notebooks: {total_modified}")


if __name__ == '__main__':
    main()
