"""
Basic usage example for the RAG Engine.
Demonstrates how to create, index, and query a RAG system.
"""

import os
from dotenv import load_dotenv
from rag_engine import create_rag_engine

# Load environment variables
load_dotenv()


def main():
    """Main example function."""

    # Example 1: Vector RAG
    print("=" * 60)
    print("Example 1: Vector RAG")
    print("=" * 60)

    # Create a vector RAG engine
    vector_rag = create_rag_engine(
        mode="vector",
        documents_path="./documents",
        vector_store_path="./vector_store"
    )

    # Index documents
    print("\nIndexing documents...")
    vector_rag.index_documents(recursive=True)

    # Query without LLM (retrieval only)
    print("\nQuerying (retrieval only)...")
    results = vector_rag.query(
        query="What are the main topics covered in the documents?",
        k=3,
        return_context=True
    )

    print(f"\nFound {results['num_results']} results:")
    for i, result in enumerate(results['results'], 1):
        print(f"\n{i}. Score: {result['score']:.3f}")
        print(f"   Source: {result['metadata']['file_name']}")
        print(f"   Content: {result['content'][:200]}...")

    # Generate response with LLM (if configured)
    if os.getenv("LLM_API_URL") and os.getenv("LLM_API_KEY"):
        print("\n\nGenerating response with LLM...")
        response = vector_rag.generate(
            query="What are the main topics covered in the documents?",
            k=3
        )

        print(f"\nAnswer: {response['answer']}")
        print(f"Used {response['num_sources']} sources")

    print("\n" + "=" * 60)
    print("Example 2: Graph RAG (requires Neo4j)")
    print("=" * 60)

    # Check if Neo4j is configured
    if all([
        os.getenv("NEO4J_URI"),
        os.getenv("NEO4J_PASSWORD"),
        os.getenv("LLM_API_URL"),
        os.getenv("LLM_API_KEY")
    ]):
        # Create a graph RAG engine
        graph_rag = create_rag_engine(
            mode="graph",
            documents_path="./documents"
        )

        # Index documents (builds knowledge graph)
        print("\nIndexing documents into knowledge graph...")
        graph_rag.index_documents(recursive=True)

        # Query the knowledge graph
        print("\nQuerying knowledge graph...")
        results = graph_rag.query(
            query="What relationships exist between the entities?",
            k=5
        )

        print(f"\nFound {results['num_results']} results from the knowledge graph")

        # Generate response using graph context
        print("\nGenerating response with graph context...")
        response = graph_rag.generate(
            query="What relationships exist between the entities?",
            k=5
        )

        print(f"\nAnswer: {response['answer']}")
        print(f"Used {response['num_sources']} graph sources")

        # Clean up
        graph_rag.close()
    else:
        print("\nSkipping Graph RAG example - Neo4j or LLM not configured")
        print("Set the following environment variables to use Graph RAG:")
        print("  - NEO4J_URI")
        print("  - NEO4J_USERNAME")
        print("  - NEO4J_PASSWORD")
        print("  - LLM_API_URL")
        print("  - LLM_API_KEY")


if __name__ == "__main__":
    main()
