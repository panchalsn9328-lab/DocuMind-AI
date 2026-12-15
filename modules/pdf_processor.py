
import fitz


def extract_pdf_text(pdf_file):
    """Extract text from every page of a PDF."""

    pages = []

    try:
        pdf_bytes = pdf_file.getvalue()

        document = fitz.open(
            stream=pdf_bytes,
            filetype="pdf"
        )

        if document.is_encrypted:
            document.close()
            raise ValueError(
                "Password-protected PDFs are not supported."
            )

        for page_number, page in enumerate(document, start=1):
            text = page.get_text("text").strip()

            if text:
                pages.append({
                    "page": page_number,
                    "text": text
                })

        document.close()

        if not pages:
            raise ValueError(
                "No readable text found in PDF. "
                "The PDF may be scanned."
            )

        return pages

    except ValueError:
        raise

    except Exception as error:
        raise RuntimeError(
            f"PDF extraction failed: {error}"
        )


def create_chunks(pages, chunk_size=2500):
    """Divide document text into smaller chunks."""

    chunks = []

    for page in pages:
        text = page["text"]

        for start in range(0, len(text), chunk_size):

            chunk = text[start:start + chunk_size]

            if chunk.strip():
                chunks.append({
                    "page": page["page"],
                    "text": chunk
                })

    return chunks


def find_relevant_chunks(question, chunks, limit=5):
    """Find relevant chunks using keyword matching."""

    stop_words = {
        "what", "when", "where", "which", "who",
        "how", "the", "is", "are", "was", "were",
        "and", "or", "for", "with", "from", "that",
        "this", "does", "did", "can", "you", "tell"
    }

    words = {
        word.lower().strip(".,?!:;()[]{}")
        for word in question.split()
    }

    words -= stop_words

    scored_chunks = []

    for chunk in chunks:

        content = chunk["text"].lower()

        score = sum(
            content.count(word)
            for word in words
            if len(word) > 2
        )

        if score > 0:
            scored_chunks.append((score, chunk))

    scored_chunks.sort(
        key=lambda item: item[0],
        reverse=True
    )

    if not scored_chunks:
        return chunks[:limit]

    return [
        item[1]
        for item in scored_chunks[:limit]
    ]
