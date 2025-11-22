"""
Example demonstrating how to switch between Vector and Graph RAG modes
using the CONTRACT_RAG_MODE environment variable.
"""

import os
from dotenv import load_dotenv
from rag_engine import create_rag_engine, RAGEngine

# Load environment variables
load_dotenv()


def demonstrate_mode_switching():
    """Demonstrate automatic mode switching based on CONTRACT_RAG_MODE."""

    print("RAG Mode Switching Example")
    print("=" * 60)

    # Example 1: Using environment variable
    print("\n1. Using CONTRACT_RAG_MODE environment variable")
    print(f"   Current mode: {os.getenv('CONTRACT_RAG_MODE', 'not set (defaults to vector)')}")

    # Create engine without specifying mode (uses env var)
    rag = create_rag_engine(documents_path="./documents")
    print(f"   Created: {type(rag).__name__}")

    # Example 2: Explicitly setting mode (overrides env var)
    print("\n2. Explicitly setting mode (overrides environment variable)")

    vector_rag = create_rag_engine(
        mode="vector",
        documents_path="./documents"
    )
    print(f"   Vector RAG: {type(vector_rag).__name__}")

    # Example 3: Using the unified RAGEngine wrapper
    print("\n3. Using the unified RAGEngine wrapper")

    with RAGEngine(documents_path="./documents") as rag_engine:
        print(f"   Engine mode: {rag_engine.mode}")
        print(f"   Engine type: {type(rag_engine.engine).__name__}")

        # Index documents
        print("\n   Indexing documents...")
        rag_engine.index_documents(recursive=True)

        # Query
        print("\n   Querying...")
        results = rag_engine.query(
            query="What is this about?",
            k=3
        )
        print(f"   Found {results['num_results']} results")

    # Example 4: Switching modes programmatically
    print("\n4. Switching modes programmatically")

    def create_rag_for_mode(mode: str):
        """Create RAG engine for specified mode."""
        try:
            rag = create_rag_engine(
                mode=mode,
                documents_path="./documents"
            )
            print(f"   {mode.upper()} mode: {type(rag).__name__} ✓")
            return rag
        except Exception as e:
            print(f"   {mode.upper()} mode: Failed - {e}")
            return None

    # Try both modes
    vector = create_rag_for_mode("vector")
    graph = create_rag_for_mode("graph")

    if graph:
        graph.close()

    print("\n" + "=" * 60)
    print("Mode switching example complete!")
    print("\nTo change modes:")
    print("  1. Set CONTRACT_RAG_MODE=vector or CONTRACT_RAG_MODE=graph in .env")
    print("  2. Or pass mode='vector' or mode='graph' to create_rag_engine()")


def compare_modes():
    """Compare results from both Vector and Graph RAG modes."""

    print("\n\nComparing Vector vs Graph RAG")
    print("=" * 60)

    query = "What are the main concepts?"

    # Vector RAG
    print("\nVector RAG:")
    try:
        vector_rag = create_rag_engine(mode="vector", documents_path="./documents")
        vector_rag.index_documents(recursive=True)
        vector_results = vector_rag.query(query, k=3)
        print(f"  Found {vector_results['num_results']} results")
    except Exception as e:
        print(f"  Error: {e}")

    # Graph RAG
    print("\nGraph RAG:")
    try:
        if all([os.getenv("NEO4J_URI"), os.getenv("NEO4J_PASSWORD")]):
            graph_rag = create_rag_engine(mode="graph", documents_path="./documents")
            graph_rag.index_documents(recursive=True)
            graph_results = graph_rag.query(query, k=3)
            print(f"  Found {graph_results['num_results']} results")
            graph_rag.close()
        else:
            print("  Skipped - Neo4j not configured")
    except Exception as e:
        print(f"  Error: {e}")

    print("\n" + "=" * 60)


if __name__ == "__main__":
    demonstrate_mode_switching()

    # Uncomment to compare modes
    # compare_modes()
