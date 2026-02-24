"""
setup.py
--------
One-command setup script for Research Copilot.

Steps:
  1. Check environment (.env file, OPENAI_API_KEY)
  2. Copy PDFs from source directory to papers/
  3. Ingest all PDFs (extract text + metadata)
  4. Update paper_catalog.json
  5. Chunk documents (both 256 and 1024 token configs)
  6. Generate embeddings and store in ChromaDB

Usage:
    python setup.py
    python setup.py --papers-dir /path/to/pdfs  # custom PDF source
    python setup.py --reset                      # full re-index
    python setup.py --small-only                 # only 256-token chunks
"""

import argparse
import shutil
import sys
from pathlib import Path

# Add project root to path
ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv

load_dotenv(ROOT / ".env")


def check_environment():
    """Verify .env file and required variables."""
    import os

    env_file = ROOT / ".env"
    if not env_file.exists():
        print("ERROR: .env file not found.")
        print("  Run: cp .env.example .env")
        print("  Then add your OPENAI_API_KEY to .env")
        sys.exit(1)

    api_key = os.getenv("OPENAI_API_KEY", "")
    if not api_key or api_key.startswith("sk-proj-your"):
        print("ERROR: OPENAI_API_KEY not set in .env")
        print("  Open .env and replace 'sk-proj-your-key-here' with your actual key.")
        sys.exit(1)

    print("Environment check passed.")


def copy_pdfs(source_dir: Path, target_dir: Path) -> list:
    """Copy PDFs from source_dir to target_dir. Returns list of copied filenames."""
    target_dir.mkdir(parents=True, exist_ok=True)
    pdf_files = list(source_dir.glob("*.pdf"))

    if not pdf_files:
        print(f"WARNING: No PDF files found in {source_dir}")
        return []

    copied = []
    for pdf in pdf_files:
        dest = target_dir / pdf.name
        if not dest.exists():
            shutil.copy2(str(pdf), str(dest))
            print(f"  Copied: {pdf.name}")
            copied.append(pdf.name)
        else:
            print(f"  Already exists: {pdf.name}")
            copied.append(pdf.name)

    return copied


def ingest_papers(papers_dir: Path) -> list:
    """Load all PDFs and return PaperDocument list."""
    from src.ingestion import load_all_papers, update_catalog

    print("\nIngesting PDFs...")
    papers = load_all_papers(papers_dir)

    if not papers:
        print("No papers loaded. Check that PDF files are in the papers/ directory.")
        return []

    print(f"Loaded {len(papers)} papers.")
    for doc in papers:
        update_catalog(doc)
        print(f"  {doc.filename}: {doc.total_pages} pages, {doc.total_chars:,} chars")

    return papers


def index_papers(papers: list, reset: bool = False, small_only: bool = False):
    """Chunk papers and store in ChromaDB."""
    from src.chunking import chunk_papers
    from src.vectorstore import add_chunks, reset_collection, get_collection_stats
    from tqdm import tqdm

    if reset:
        print("\nResetting ChromaDB collection...")
        reset_collection()

    # Config 1: 256 tokens
    print("\nChunking with Config 1 (256 tokens)...")
    chunks_small = chunk_papers(papers, chunk_size=256, chunk_overlap=20)
    print(f"  Generated {len(chunks_small)} chunks")

    print("Uploading 256-token chunks to ChromaDB...")
    added = add_chunks(chunks_small)
    print(f"  Added {added} chunks.")

    # Config 2: 1024 tokens (stored in separate collection)
    if not small_only:
        print("\nChunking with Config 2 (1024 tokens)...")
        chunks_large = chunk_papers(papers, chunk_size=1024, chunk_overlap=20)
        print(f"  Generated {len(chunks_large)} chunks")

        print("Uploading 1024-token chunks to ChromaDB (collection: research_papers_1024)...")
        added_large = add_chunks(chunks_large, collection_name="research_papers_1024")
        print(f"  Added {added_large} chunks.")

    stats = get_collection_stats()
    print(f"\nCollection stats:")
    print(f"  Total chunks (256-token): {stats['total_chunks']}")
    print(f"  Papers indexed: {stats['total_papers']}")


def main():
    parser = argparse.ArgumentParser(
        description="Setup Research Copilot: copy PDFs, ingest, and index into ChromaDB."
    )
    parser.add_argument(
        "--papers-dir",
        type=str,
        default=str(ROOT.parent / "papers_20"),
        help="Source directory with PDF files (default: ../papers_20)",
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Delete and recreate ChromaDB collection before indexing.",
    )
    parser.add_argument(
        "--small-only",
        action="store_true",
        help="Only index 256-token chunks (skip 1024-token config).",
    )
    args = parser.parse_args()

    print("=" * 60)
    print("Research Copilot — Setup")
    print("=" * 60)

    # Step 1: Check environment
    check_environment()

    # Step 2: Copy PDFs
    source_dir = Path(args.papers_dir)
    target_dir = ROOT / "papers"

    if source_dir != target_dir and source_dir.exists():
        print(f"\nCopying PDFs from: {source_dir}")
        copied = copy_pdfs(source_dir, target_dir)
        print(f"Total PDFs available: {len(list(target_dir.glob('*.pdf')))}")
    elif not source_dir.exists():
        print(f"\nSource directory not found: {source_dir}")
        print("Checking papers/ directory directly...")
        existing_pdfs = list(target_dir.glob("*.pdf"))
        if not existing_pdfs:
            print("ERROR: No PDFs found. Please add your PDF files to the papers/ directory.")
            sys.exit(1)
        print(f"Found {len(existing_pdfs)} PDFs in papers/")

    # Step 3: Ingest
    papers = ingest_papers(target_dir)
    if not papers:
        print("\nSetup incomplete: no papers were ingested.")
        sys.exit(1)

    # Step 4: Index
    index_papers(papers, reset=args.reset, small_only=args.small_only)

    print("\n" + "=" * 60)
    print("Setup complete!")
    print("=" * 60)
    print(f"\nNext step: Launch the app with:")
    print(f"  streamlit run app/main.py")
    print()


if __name__ == "__main__":
    main()
