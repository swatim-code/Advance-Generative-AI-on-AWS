"""
Module 3, slide 21 — Why chunking strategy decides answer quality.

Compares two strategies on the SAME document:
  A. Fixed-size  -- cut every N characters
  B. Structure-aware -- cut on headings and paragraphs

NO AWS REQUIRED. Pure Python. This demo cannot fail in front of a room.

Run:  python 02_chunking.py
"""

import re
import textwrap

# ------------------------------------------------------------- the document
# Deliberately written so a fixed-size cut orphans a heading from its rules.
DOCUMENT = """\
Returns and Refunds Policy

Refund policy for European customers

Customers in the European Union may return any item within 30 days of
delivery for a full refund. The item must be unused and in its original
packaging. Return shipping is paid by us. Refunds are processed within
five working days of the item arriving at our warehouse.

Refund policy for Indian customers

Customers in India may return items within 7 days of delivery. The item
must be unused. Return shipping is paid by the customer unless the item
arrived damaged. Refunds are issued to the original payment method within
ten working days.

Damaged items

If an item arrives damaged, contact support within 48 hours with a photo.
Damaged items are replaced free of charge in all regions, and return
shipping is always paid by us.
"""


# ---------------------------------------------------------------- strategies
def chunk_fixed(text, size=300, overlap=0):
    """Cut every `size` characters, regardless of what is there."""
    chunks = []
    start = 0
    while start < len(text):
        chunks.append(text[start:start + size])
        start += size - overlap
    return chunks


def chunk_structured(text):
    """Keep each heading with the paragraph that follows it."""
    blocks = [b.strip() for b in text.split("\n\n") if b.strip()]
    chunks = []
    pending_heading = None

    for block in blocks:
        single_line = "\n" not in block
        looks_like_heading = single_line and len(block) < 60 and not block.endswith(".")

        if looks_like_heading:
            pending_heading = block
            continue

        if pending_heading:
            chunks.append(f"{pending_heading}\n\n{block}")
            pending_heading = None
        else:
            chunks.append(block)

    if pending_heading:
        chunks.append(pending_heading)
    return chunks


# -------------------------------------------------------------------- output
def rule(char="=", width=78):
    print(char * width)


def show_chunks(title, chunks):
    rule()
    print(f"  {title}  ({len(chunks)} chunks)")
    rule()
    for i, ch in enumerate(chunks, 1):
        preview = ch.replace("\n", " ").strip()
        preview = re.sub(r"\s+", " ", preview)
        print(f"\n  --- chunk {i}  ({len(ch)} chars) ---")
        for line in textwrap.wrap(preview, width=70):
            print(f"  {line}")
    print()


def mentions(chunk, word):
    return word.lower() in chunk.lower()


# ---------------------------------------------------------------------- demo
if __name__ == "__main__":

    fixed = chunk_fixed(DOCUMENT, size=200)
    structured = chunk_structured(DOCUMENT)

    show_chunks("STRATEGY A — FIXED SIZE, 200 characters", fixed)
    show_chunks("STRATEGY B — STRUCTURE AWARE", structured)

    # --- the test -----------------------------------------------------
    rule()
    print("  THE TEST — a customer asks: 'How long do I have to return an item?'")
    rule()
    print("""
  For the answer to be safe, the chunk that gets retrieved must contain
  BOTH the rule (a number of days) AND the region it applies to.
""")
    rule("-")
    print(f'  {"STRATEGY":<14}{"CHUNK":<8}{"HAS A RULE":<13}{"HAS ITS REGION":<17}SAFE?')
    rule("-")

    for label, chunks in (("Fixed size", fixed), ("Structured", structured)):
        for i, ch in enumerate(chunks, 1):
            has_rule = bool(re.search(r"\b(30|7|ten|five)\b.{0,30}(days|working days)", ch, re.I))
            if not has_rule:
                continue
            has_region = mentions(ch, "European") or mentions(ch, "India")
            verdict = "yes" if has_region else "NO -- DANGEROUS"
            print(f'  {label:<14}{i:<8}{"yes":<13}{("yes" if has_region else "no"):<17}{verdict}')

    print()
    rule()
    print("  THE POINT")
    rule()
    print("""
  Look at fixed-size chunk 3. It contains a rule -- "within 7 days of
  delivery" -- and nothing at all indicating WHO that rule applies to.

  The heading that scoped it, "Refund policy for Indian customers", ended
  up in chunk 2. The cut fell between the heading and its rules, because
  the splitter counts characters and knows nothing about meaning.

  Now a customer in Europe asks how long they have to return an item.
  Chunk 3 looks relevant -- it is about returns and it has a number of
  days in it. It gets retrieved. The model answers confidently: 7 days.

  Nothing errored. No exception was raised. Your monitoring is green.
  You have simply told a customer the wrong policy.

  Cutting on structure instead of on character count keeps every rule
  with the heading that scopes it. Compare strategy B -- each chunk is
  self-contained and safe to retrieve on its own.

  Two things worth knowing:

  * Overlap helps but does not fix this. Try chunk_fixed(DOCUMENT,
    size=200, overlap=50) and see how much it actually rescues.

  * AWS's starting point for most documents is 1000-token chunks with
    200-token overlap. Start there, then tune against your own content
    and your own retrieval results.
""")
