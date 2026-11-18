from pathlib import Path
from typing import List, Any
from langchain_community.document_loaders import PyPDFLoader


def load_documents() -> List[Any]:
    current_dir = Path(__file__).resolve().parent
    llm_dir = current_dir.parent
    data_path = llm_dir / "knowladge_base"
    print(f"[Debug] Data path: {data_path}")

    documents = []

    pdf_files = list(data_path.glob('**/*.pdf'))
    print(f'[Debug] Found {len(pdf_files)} PDF files: {[str(f) for f in pdf_files]}')
    for pdf_file in pdf_files:
        print(f"[DEBUG] Loading PDF: {pdf_file}")
        try:
            loader = PyPDFLoader(str(pdf_file))
            loaded = loader.load()
            print(f"[DEBUG] Loaded {len(loaded)} PDF docs from {pdf_file}")
            documents.extend(loaded)
        except Exception as e:
            print(f"[ERROR] Failed to load PDF {pdf_file}: {e}")

    return documents

# if __name__ == "__main__":
#     docs = load_documents()
#     print(f"Loaded {len(docs)} documents(pages in total).")
#     print("Example document:", docs[0] if docs else None)