"""Tests for the document loader module."""

import tempfile
import os
from pathlib import Path
import pytest
from rag_engine.document_loader import MarkdownLoader


@pytest.fixture
def temp_docs_dir():
    """Create a temporary directory with test markdown files."""
    with tempfile.TemporaryDirectory() as tmpdir:
        # Create test markdown files
        test_md_1 = Path(tmpdir) / "test1.md"
        test_md_1.write_text("""# Test Document 1

This is a test document with some content.

## Section 1

Some information here.

## Section 2

More information here.
""")

        test_md_2 = Path(tmpdir) / "test2.md"
        test_md_2.write_text("""# Test Document 2

Another test document.

- Item 1
- Item 2
- Item 3

Some **bold** and *italic* text.
""")

        # Create subdirectory with another file
        subdir = Path(tmpdir) / "subdir"
        subdir.mkdir()
        test_md_3 = subdir / "test3.md"
        test_md_3.write_text("""# Nested Document

This is in a subdirectory.
""")

        yield tmpdir


def test_markdown_loader_initialization(temp_docs_dir):
    """Test MarkdownLoader initialization."""
    loader = MarkdownLoader(
        documents_path=temp_docs_dir,
        chunk_size=100,
        chunk_overlap=20
    )

    assert loader.documents_path == Path(temp_docs_dir)
    assert loader.chunk_size == 100
    assert loader.chunk_overlap == 20


def test_load_file(temp_docs_dir):
    """Test loading a single markdown file."""
    loader = MarkdownLoader(documents_path=temp_docs_dir)
    file_path = Path(temp_docs_dir) / "test1.md"

    text = loader.load_file(file_path)

    assert isinstance(text, str)
    assert "Test Document 1" in text
    assert "Section 1" in text
    assert len(text) > 0


def test_load_documents(temp_docs_dir):
    """Test loading all markdown documents."""
    loader = MarkdownLoader(documents_path=temp_docs_dir)

    documents = loader.load_documents(recursive=False)

    assert len(documents) == 2  # test1.md and test2.md
    assert all(hasattr(doc, 'page_content') for doc in documents)
    assert all(hasattr(doc, 'metadata') for doc in documents)


def test_load_documents_recursive(temp_docs_dir):
    """Test loading documents recursively."""
    loader = MarkdownLoader(documents_path=temp_docs_dir)

    documents = loader.load_documents(recursive=True)

    assert len(documents) == 3  # test1.md, test2.md, and test3.md
    assert any("Nested Document" in doc.page_content for doc in documents)


def test_load_and_chunk(temp_docs_dir):
    """Test loading and chunking documents."""
    loader = MarkdownLoader(
        documents_path=temp_docs_dir,
        chunk_size=50,
        chunk_overlap=10
    )

    chunked_docs = loader.load_and_chunk(recursive=False)

    assert len(chunked_docs) > 2  # Should have more chunks than original docs
    assert all('chunk_index' in doc.metadata for doc in chunked_docs)
    assert all('total_chunks' in doc.metadata for doc in chunked_docs)


def test_load_single_file(temp_docs_dir):
    """Test loading a single file without chunking."""
    loader = MarkdownLoader(documents_path=temp_docs_dir)
    file_path = str(Path(temp_docs_dir) / "test1.md")

    documents = loader.load_single_file(file_path, chunk=False)

    assert len(documents) == 1
    assert "Test Document 1" in documents[0].page_content


def test_load_single_file_with_chunking(temp_docs_dir):
    """Test loading a single file with chunking."""
    loader = MarkdownLoader(
        documents_path=temp_docs_dir,
        chunk_size=50,
        chunk_overlap=10
    )
    file_path = str(Path(temp_docs_dir) / "test1.md")

    documents = loader.load_single_file(file_path, chunk=True)

    assert len(documents) > 1
    assert all('chunk_index' in doc.metadata for doc in documents)


def test_metadata_extraction(temp_docs_dir):
    """Test that metadata is properly extracted."""
    loader = MarkdownLoader(documents_path=temp_docs_dir)
    documents = loader.load_documents(recursive=False)

    for doc in documents:
        assert 'source' in doc.metadata
        assert 'file_name' in doc.metadata
        assert 'file_path' in doc.metadata
        assert doc.metadata['file_name'].endswith('.md')


def test_nonexistent_directory():
    """Test that loading from nonexistent directory raises error."""
    loader = MarkdownLoader(documents_path="/nonexistent/path")

    with pytest.raises(ValueError, match="does not exist"):
        loader.load_documents()
