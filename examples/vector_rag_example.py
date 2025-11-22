"""
Vector RAG detailed example.
Shows various ways to use the Vector RAG engine.
"""

import os
from dotenv import load_dotenv
from rag_engine import create_rag_engine, LLMAdapter
from rag_engine.embeddings import MPNetEmbeddings

# Load environment variables
load_dotenv()


def main():
    """Main function demonstrating Vector RAG usage."""

    print("Vector RAG Detailed Example")
    print("=" * 60)

    # Initialize embeddings
    embeddings = MPNetEmbeddings()

    # Initialize LLM (if configured)
    llm = None
    if os.getenv("LLM_API_URL") and os.getenv("LLM_API_KEY"):
        llm = LLMAdapter(
            api_url=os.getenv("LLM_API_URL"),
            api_key=os.getenv("LLM_API_KEY"),
            model_name=os.getenv("LLM_MODEL_NAME", "gpt-3.5-turbo")
        )

    # Create Vector RAG engine
    rag = create_rag_engine(
        mode="vector",
        documents_path="./documents",
        vector_store_path="./vector_store",
        chunk_size=500,
        chunk_overlap=50
    )

    # Index documents
    print("\n1. Indexing documents...")
    rag.index_documents(
        file_pattern="*.md",
        recursive=True,
        force_reindex=False  # Use existing index if available
    )

    # Example 1: Simple retrieval
    print("\n2. Simple retrieval (top 5 results)...")
    query = "What is RAG?"
    results = rag.retrieve(query, k=5)

    for i, (doc, score) in enumerate(results, 1):
        print(f"\nResult {i} (score: {score:.3f}):")
        print(f"  File: {doc.metadata['file_name']}")
        print(f"  Content: {doc.page_content[:150]}...")

    # Example 2: Query with context
    print("\n3. Query with context...")
    query_result = rag.query(
        query="Explain the benefits of using RAG",
        k=3,
        return_context=True
    )

    print(f"\nQuery: {query_result['query']}")
    print(f"Results: {query_result['num_results']}")
    if 'context' in query_result:
        print(f"\nContext preview:")
        print(query_result['context'][:300] + "...")

    # Example 3: Generate response (if LLM is configured)
    if llm:
        print("\n4. Generating response with LLM...")
        response = rag.generate(
            query="How does vector similarity search work in RAG?",
            k=3,
            include_sources=True,
            temperature=0.7
        )

        print(f"\nQuery: {response['query']}")
        print(f"\nAnswer:\n{response['answer']}")
        print(f"\nUsed {response['num_sources']} sources:")
        for i, source in enumerate(response['sources'][:3], 1):
            print(f"  {i}. {source['metadata']['file_name']} (score: {source['score']:.3f})")

    # Example 4: Adding new documents
    print("\n5. Adding new documents...")
    from langchain.schema import Document

    new_docs = [
        Document(
            page_content="RAG combines retrieval and generation for better AI responses.",
            metadata={"source": "custom", "file_name": "custom_doc.md"}
        ),
        Document(
            page_content="Vector embeddings capture semantic meaning of text.",
            metadata={"source": "custom", "file_name": "custom_doc.md"}
        )
    ]

    rag.add_documents(new_docs)
    print("Added 2 new documents to the vector store")

    # Verify new documents are searchable
    results = rag.retrieve("semantic meaning", k=2)
    print(f"\nSearch for 'semantic meaning' found {len(results)} results")

    print("\n" + "=" * 60)
    print("Example complete!")


if __name__ == "__main__":
    main()
