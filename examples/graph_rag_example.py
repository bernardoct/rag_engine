"""
Graph RAG detailed example.
Shows how to use the Neo4j Graph RAG engine.
"""

import os
from dotenv import load_dotenv
from rag_engine import create_rag_engine

# Load environment variables
load_dotenv()


def main():
    """Main function demonstrating Graph RAG usage."""

    print("Graph RAG Detailed Example")
    print("=" * 60)

    # Check prerequisites
    if not all([
        os.getenv("NEO4J_URI"),
        os.getenv("NEO4J_PASSWORD"),
        os.getenv("LLM_API_URL"),
        os.getenv("LLM_API_KEY")
    ]):
        print("\nError: Missing required environment variables")
        print("Please set the following:")
        print("  - NEO4J_URI (e.g., bolt://localhost:7687)")
        print("  - NEO4J_USERNAME (default: neo4j)")
        print("  - NEO4J_PASSWORD")
        print("  - LLM_API_URL")
        print("  - LLM_API_KEY")
        print("  - LLM_MODEL_NAME (optional)")
        return

    # Create Graph RAG engine with custom entity types
    print("\n1. Creating Graph RAG engine...")
    rag = create_rag_engine(
        mode="graph",
        documents_path="./documents",
        entities=[
            "Person", "Organization", "Technology", "Concept",
            "Product", "Service", "Location", "Event"
        ],
        relations=[
            "WORKS_FOR", "USES", "PART_OF", "RELATED_TO",
            "MENTIONS", "LOCATED_IN", "PROVIDES", "DESCRIBES"
        ],
        chunk_size=500,
        chunk_overlap=50
    )

    # Index documents (builds knowledge graph)
    print("\n2. Indexing documents into knowledge graph...")
    print("   This may take a while as it extracts entities and relationships...")
    rag.index_documents(
        file_pattern="*.md",
        recursive=True,
        force_reindex=False  # Set to True to rebuild from scratch
    )

    # Example 1: Query the knowledge graph
    print("\n3. Querying knowledge graph...")
    results = rag.query(
        query="What technologies are mentioned?",
        k=5,
        return_graph=True
    )

    print(f"\nQuery: {results['query']}")
    print(f"Found {results['num_results']} results")

    # Display results
    for i, result in enumerate(results['results'][:3], 1):
        print(f"\nResult {i}:")
        print(f"  {result}")

    # Example 2: Generate response with graph context
    print("\n4. Generating response with graph context...")
    response = rag.generate(
        query="How are the different technologies related to each other?",
        k=5,
        include_sources=True
    )

    print(f"\nQuery: {response['query']}")
    print(f"\nAnswer:\n{response['answer']}")
    print(f"\nUsed {response['num_sources']} graph sources")

    # Example 3: Entity-focused query
    print("\n5. Entity-focused query...")
    response = rag.generate(
        query="What organizations are mentioned and what do they do?",
        k=7,
        include_sources=False
    )

    print(f"\nAnswer:\n{response['answer']}")

    # Example 4: Relationship query
    print("\n6. Relationship query...")
    response = rag.generate(
        query="What are the key relationships between entities?",
        k=10
    )

    print(f"\nAnswer:\n{response['answer']}")

    # Clean up
    print("\n7. Closing Neo4j connection...")
    rag.close()

    print("\n" + "=" * 60)
    print("Graph RAG example complete!")
    print("\nNote: The knowledge graph persists in Neo4j.")
    print("You can visualize it using Neo4j Browser at http://localhost:7474")


if __name__ == "__main__":
    main()
