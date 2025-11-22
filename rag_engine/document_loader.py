"""
Document loader for markdown files with chunking support.
"""

import os
from pathlib import Path
from typing import List, Optional, Dict, Any
import markdown
from bs4 import BeautifulSoup
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document
from pydantic import BaseModel


class DocumentMetadata(BaseModel):
    """Metadata for a document."""
    source: str
    file_name: str
    file_path: str
    chunk_index: Optional[int] = None
    total_chunks: Optional[int] = None


class MarkdownLoader:
    """
    Loads and processes markdown documents.
    Converts markdown to plain text while preserving structure.
    """

    def __init__(
        self,
        documents_path: str,
        chunk_size: int = 500,
        chunk_overlap: int = 50,
        extract_metadata: bool = True
    ):
        """
        Initialize the markdown loader.

        Args:
            documents_path: Path to directory containing markdown files
            chunk_size: Size of text chunks for splitting
            chunk_overlap: Overlap between chunks
            extract_metadata: Whether to extract metadata from documents
        """
        self.documents_path = Path(documents_path)
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.extract_metadata = extract_metadata

        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""]
        )

    def load_file(self, file_path: Path) -> str:
        """
        Load a single markdown file and convert to text.

        Args:
            file_path: Path to the markdown file

        Returns:
            Processed text content
        """
        with open(file_path, 'r', encoding='utf-8') as f:
            md_content = f.read()

        # Convert markdown to HTML
        html = markdown.markdown(md_content, extensions=['extra', 'codehilite'])

        # Convert HTML to plain text while preserving structure
        soup = BeautifulSoup(html, 'html.parser')
        text = soup.get_text(separator='\n', strip=True)

        return text

    def load_documents(
        self,
        file_pattern: str = "*.md",
        recursive: bool = True
    ) -> List[Document]:
        """
        Load all markdown documents from the documents path.

        Args:
            file_pattern: Glob pattern for matching files
            recursive: Whether to search recursively

        Returns:
            List of Document objects
        """
        if not self.documents_path.exists():
            raise ValueError(f"Documents path does not exist: {self.documents_path}")

        # Find all matching files
        if recursive:
            files = list(self.documents_path.rglob(file_pattern))
        else:
            files = list(self.documents_path.glob(file_pattern))

        if not files:
            raise ValueError(f"No markdown files found in {self.documents_path}")

        documents = []
        for file_path in files:
            # Load and process the file
            text = self.load_file(file_path)

            # Create metadata
            metadata = {
                "source": str(file_path),
                "file_name": file_path.name,
                "file_path": str(file_path.absolute())
            }

            # Create document
            doc = Document(page_content=text, metadata=metadata)
            documents.append(doc)

        return documents

    def load_and_chunk(
        self,
        file_pattern: str = "*.md",
        recursive: bool = True
    ) -> List[Document]:
        """
        Load markdown documents and split them into chunks.

        Args:
            file_pattern: Glob pattern for matching files
            recursive: Whether to search recursively

        Returns:
            List of chunked Document objects
        """
        documents = self.load_documents(file_pattern, recursive)

        # Split documents into chunks
        chunked_docs = []
        for doc in documents:
            chunks = self.text_splitter.split_text(doc.page_content)

            for i, chunk in enumerate(chunks):
                # Copy metadata and add chunk info
                chunk_metadata = doc.metadata.copy()
                chunk_metadata["chunk_index"] = i
                chunk_metadata["total_chunks"] = len(chunks)

                chunked_doc = Document(
                    page_content=chunk,
                    metadata=chunk_metadata
                )
                chunked_docs.append(chunked_doc)

        return chunked_docs

    def load_single_file(
        self,
        file_path: str,
        chunk: bool = True
    ) -> List[Document]:
        """
        Load a single markdown file.

        Args:
            file_path: Path to the markdown file
            chunk: Whether to chunk the document

        Returns:
            List of Document objects (single doc if not chunked, multiple if chunked)
        """
        path = Path(file_path)
        if not path.exists():
            raise ValueError(f"File does not exist: {file_path}")

        text = self.load_file(path)

        metadata = {
            "source": str(path),
            "file_name": path.name,
            "file_path": str(path.absolute())
        }

        if not chunk:
            return [Document(page_content=text, metadata=metadata)]

        # Chunk the document
        chunks = self.text_splitter.split_text(text)
        chunked_docs = []

        for i, chunk_text in enumerate(chunks):
            chunk_metadata = metadata.copy()
            chunk_metadata["chunk_index"] = i
            chunk_metadata["total_chunks"] = len(chunks)

            chunked_docs.append(
                Document(page_content=chunk_text, metadata=chunk_metadata)
            )

        return chunked_docs

    @staticmethod
    def extract_frontmatter(md_content: str) -> Dict[str, Any]:
        """
        Extract YAML frontmatter from markdown content.

        Args:
            md_content: Raw markdown content

        Returns:
            Dictionary of frontmatter metadata
        """
        import re
        import yaml

        # Check for YAML frontmatter
        frontmatter_pattern = r'^---\s*\n(.*?)\n---\s*\n'
        match = re.match(frontmatter_pattern, md_content, re.DOTALL)

        if match:
            try:
                frontmatter = yaml.safe_load(match.group(1))
                return frontmatter if isinstance(frontmatter, dict) else {}
            except yaml.YAMLError:
                return {}

        return {}
