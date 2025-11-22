"""
Graph-based RAG engine using Neo4j for knowledge graph construction and retrieval.
"""

import os
import asyncio
from pathlib import Path
from typing import List, Optional, Dict, Any, Tuple
from neo4j import GraphDatabase
from neo4j_graphrag.llm import LLMInterface, LLMResponse
from neo4j_graphrag.experimental.pipeline.kg_builder import SimpleKGPipeline
from neo4j_graphrag.retrievers import VectorRetriever, VectorCypherRetriever
from langchain.schema import Document

from .embeddings import MPNetEmbeddings, Neo4jEmbeddingAdapter
from .document_loader import MarkdownLoader
from .llm_adapter import LLMAdapter


class CustomLLMInterface(LLMInterface):
    """
    Custom LLM interface that wraps our LLMAdapter for use with Neo4j GraphRAG.
    Implements the LLMInterface required by Neo4j GraphRAG.
    """

    def __init__(self, llm_adapter: LLMAdapter):
        """
        Initialize the custom LLM interface.

        Args:
            llm_adapter: The LLMAdapter instance to wrap
        """
        self.llm_adapter = llm_adapter
        self.model_name = llm_adapter.config.model_name

    async def ainvoke(self, input: str) -> LLMResponse:
        """
        Asynchronously invoke the LLM.

        Args:
            input: The input text/prompt

        Returns:
            LLMResponse object
        """
        response = await self.llm_adapter.generate(input)
        return LLMResponse(content=response)

    def invoke(self, input: str) -> LLMResponse:
        """
        Synchronously invoke the LLM.

        Args:
            input: The input text/prompt

        Returns:
            LLMResponse object
        """
        response = self.llm_adapter.generate_sync(input)
        return LLMResponse(content=response)


class GraphRAG:
    """
    Graph-based Retrieval Augmented Generation engine using Neo4j.
    Builds and queries knowledge graphs for enhanced retrieval.
    """

    def __init__(
        self,
        documents_path: str,
        neo4j_uri: Optional[str] = None,
        neo4j_username: Optional[str] = None,
        neo4j_password: Optional[str] = None,
        neo4j_database: Optional[str] = None,
        embeddings: Optional[MPNetEmbeddings] = None,
        llm: Optional[LLMAdapter] = None,
        chunk_size: int = 500,
        chunk_overlap: int = 50,
        entities: Optional[List[str]] = None,
        relations: Optional[List[str]] = None,
        patterns: Optional[List[Tuple[str, str, str]]] = None
    ):
        """
        Initialize the Graph RAG engine.

        Args:
            documents_path: Path to directory containing markdown documents
            neo4j_uri: Neo4j connection URI
            neo4j_username: Neo4j username
            neo4j_password: Neo4j password
            neo4j_database: Neo4j database name
            embeddings: Embeddings model (uses MPNetEmbeddings if None)
            llm: LLM adapter for entity extraction and generation
            chunk_size: Size of text chunks
            chunk_overlap: Overlap between chunks
            entities: List of entity types to extract (default: generic set)
            relations: List of relation types to extract (default: generic set)
            patterns: List of (entity, relation, entity) patterns
        """
        self.documents_path = Path(documents_path)
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

        # Neo4j configuration
        self.neo4j_uri = neo4j_uri or os.getenv("NEO4J_URI", "bolt://localhost:7687")
        self.neo4j_username = neo4j_username or os.getenv("NEO4J_USERNAME", "neo4j")
        self.neo4j_password = neo4j_password or os.getenv("NEO4J_PASSWORD", "")
        self.neo4j_database = neo4j_database or os.getenv("NEO4J_DATABASE", "neo4j")

        if not self.neo4j_password:
            raise ValueError("Neo4j password must be provided via parameter or NEO4J_PASSWORD env variable")

        # Initialize Neo4j driver
        self.driver = GraphDatabase.driver(
            self.neo4j_uri,
            auth=(self.neo4j_username, self.neo4j_password)
        )

        # Initialize embeddings
        self.embeddings = embeddings or MPNetEmbeddings()
        self.embedding_adapter = Neo4jEmbeddingAdapter(self.embeddings)

        # Initialize LLM
        self.llm = llm
        self.llm_interface = CustomLLMInterface(llm) if llm else None

        # Document loader
        self.document_loader = MarkdownLoader(
            documents_path=documents_path,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        )

        # Knowledge graph schema
        self.entities = entities or [
            "Person", "Organization", "Location", "Event", "Concept",
            "Document", "Technology", "Product", "Service"
        ]
        self.relations = relations or [
            "WORKS_FOR", "LOCATED_IN", "PART_OF", "RELATED_TO",
            "MENTIONS", "DESCRIBES", "USES", "PROVIDES", "CONTAINS"
        ]
        self.patterns = patterns

        # Pipeline and retriever
        self.kg_pipeline: Optional[SimpleKGPipeline] = None
        self.retriever: Optional[VectorRetriever] = None

    def index_documents(
        self,
        file_pattern: str = "*.md",
        recursive: bool = True,
        force_reindex: bool = False
    ) -> None:
        """
        Index all markdown documents into the Neo4j knowledge graph.

        Args:
            file_pattern: Glob pattern for matching files
            recursive: Whether to search recursively
            force_reindex: Force re-indexing (clears existing graph)
        """
        if force_reindex:
            self._clear_graph()

        if self.llm_interface is None:
            raise ValueError("LLM is required for indexing documents")

        print(f"Indexing documents from {self.documents_path} into Neo4j...")

        # Load documents
        documents = self.document_loader.load_and_chunk(
            file_pattern=file_pattern,
            recursive=recursive
        )

        if not documents:
            raise ValueError(f"No documents found to index in {self.documents_path}")

        print(f"Loaded {len(documents)} document chunks")

        # Create pipeline
        self.kg_pipeline = SimpleKGPipeline(
            llm=self.llm_interface,
            driver=self.driver,
            embedder=self.embedding_adapter,
            entities=self.entities,
            relations=self.relations,
            on_error="IGNORE",
            from_pdf=False  # We're using preprocessed text from markdown
        )

        # Process each document
        print("Building knowledge graph...")
        for i, doc in enumerate(documents, 1):
            print(f"Processing document {i}/{len(documents)}...")
            try:
                # Run pipeline asynchronously
                asyncio.run(self.kg_pipeline.run_async(text=doc.page_content))
            except Exception as e:
                print(f"Error processing document {i}: {e}")
                continue

        # Create retriever
        self._initialize_retriever()

        print(f"Successfully indexed {len(documents)} documents into Neo4j knowledge graph")

    def add_documents(self, documents: List[Document]) -> None:
        """
        Add new documents to the knowledge graph.

        Args:
            documents: List of documents to add
        """
        if self.kg_pipeline is None:
            raise ValueError("Pipeline not initialized. Call index_documents() first.")

        print(f"Adding {len(documents)} documents to knowledge graph...")

        for i, doc in enumerate(documents, 1):
            print(f"Processing document {i}/{len(documents)}...")
            try:
                asyncio.run(self.kg_pipeline.run_async(text=doc.page_content))
            except Exception as e:
                print(f"Error processing document {i}: {e}")
                continue

        print(f"Successfully added {len(documents)} documents")

    def retrieve(
        self,
        query: str,
        k: int = 5,
        retrieval_query: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """
        Retrieve relevant information from the knowledge graph.

        Args:
            query: Query string
            k: Number of results to retrieve
            retrieval_query: Custom Cypher query for retrieval (optional)

        Returns:
            List of retrieved results
        """
        if self.retriever is None:
            self._initialize_retriever()

        # Perform search
        results = self.retriever.search(
            query_text=query,
            top_k=k
        )

        return results

    def query(
        self,
        query: str,
        k: int = 5,
        return_graph: bool = False
    ) -> Dict[str, Any]:
        """
        Query the knowledge graph without LLM generation.

        Args:
            query: Query string
            k: Number of results to retrieve
            return_graph: Whether to return graph structure

        Returns:
            Dictionary with retrieved results and metadata
        """
        results = self.retrieve(query, k=k)

        response = {
            "query": query,
            "num_results": len(results),
            "results": results
        }

        if return_graph:
            # Get graph structure for the query
            graph_data = self._get_graph_context(query)
            response["graph"] = graph_data

        return response

    def generate(
        self,
        query: str,
        k: int = 5,
        system_prompt: Optional[str] = None,
        include_sources: bool = True,
        **llm_kwargs
    ) -> Dict[str, Any]:
        """
        Generate a response using Graph RAG (retrieve + generate).

        Args:
            query: User query
            k: Number of results to retrieve
            system_prompt: Custom system prompt (optional)
            include_sources: Whether to include source information in response
            **llm_kwargs: Additional arguments for LLM generation

        Returns:
            Dictionary with generated response and metadata
        """
        if self.llm is None:
            raise ValueError("LLM not configured. Cannot generate responses.")

        # Retrieve relevant information from graph
        results = self.retrieve(query, k=k)

        # Format context from graph results
        context = self._format_context(results)

        # Create prompt
        if system_prompt is None:
            system_prompt = (
                "You are a helpful assistant with access to a knowledge graph. "
                "Use the provided context from the knowledge graph to answer the user's question. "
                "If the context doesn't contain relevant information, say so clearly."
            )

        prompt = f"""Context from Knowledge Graph:
{context}

Question: {query}

Answer:"""

        # Generate response
        response_text = self.llm.generate_sync(
            prompt=prompt,
            system_prompt=system_prompt,
            **llm_kwargs
        )

        response = {
            "query": query,
            "answer": response_text,
            "num_sources": len(results)
        }

        if include_sources:
            response["sources"] = results

        return response

    async def agenerate(
        self,
        query: str,
        k: int = 5,
        system_prompt: Optional[str] = None,
        include_sources: bool = True,
        **llm_kwargs
    ) -> Dict[str, Any]:
        """
        Asynchronously generate a response using Graph RAG.

        Args:
            query: User query
            k: Number of results to retrieve
            system_prompt: Custom system prompt (optional)
            include_sources: Whether to include source information in response
            **llm_kwargs: Additional arguments for LLM generation

        Returns:
            Dictionary with generated response and metadata
        """
        if self.llm is None:
            raise ValueError("LLM not configured. Cannot generate responses.")

        # Retrieve relevant information from graph
        results = self.retrieve(query, k=k)

        # Format context from graph results
        context = self._format_context(results)

        # Create prompt
        if system_prompt is None:
            system_prompt = (
                "You are a helpful assistant with access to a knowledge graph. "
                "Use the provided context from the knowledge graph to answer the user's question. "
                "If the context doesn't contain relevant information, say so clearly."
            )

        prompt = f"""Context from Knowledge Graph:
{context}

Question: {query}

Answer:"""

        # Generate response asynchronously
        response_text = await self.llm.generate(
            prompt=prompt,
            system_prompt=system_prompt,
            **llm_kwargs
        )

        response = {
            "query": query,
            "answer": response_text,
            "num_sources": len(results)
        }

        if include_sources:
            response["sources"] = results

        return response

    def _initialize_retriever(self) -> None:
        """Initialize the vector retriever for the knowledge graph."""
        self.retriever = VectorRetriever(
            driver=self.driver,
            index_name="text_embeddings",
            embedder=self.embedding_adapter
        )

    def _format_context(self, results: List[Dict[str, Any]]) -> str:
        """Format retrieved graph results into a context string."""
        if not results:
            return "No relevant information found in the knowledge graph."

        context_parts = []
        for i, result in enumerate(results, 1):
            # Extract relevant fields from Neo4j result
            if isinstance(result, dict):
                # Handle different result formats
                text = result.get("text", result.get("content", str(result)))
                score = result.get("score", "N/A")
                context_parts.append(f"[{i}] (Score: {score})\n{text}")
            else:
                context_parts.append(f"[{i}]\n{result}")

        return "\n\n".join(context_parts)

    def _get_graph_context(self, query: str) -> Dict[str, Any]:
        """
        Get graph structure relevant to the query.

        Args:
            query: Query string

        Returns:
            Dictionary with nodes and relationships
        """
        # This is a simplified version - can be expanded for more complex graph queries
        with self.driver.session(database=self.neo4j_database) as session:
            # Query for relevant subgraph
            result = session.run("""
                MATCH (n)
                WHERE n.text CONTAINS $query
                OPTIONAL MATCH (n)-[r]->(m)
                RETURN n, r, m
                LIMIT 50
            """, query=query)

            nodes = []
            relationships = []

            for record in result:
                if record["n"]:
                    nodes.append(dict(record["n"]))
                if record["r"]:
                    relationships.append({
                        "type": type(record["r"]).__name__,
                        "properties": dict(record["r"])
                    })
                if record["m"]:
                    nodes.append(dict(record["m"]))

            return {
                "nodes": nodes,
                "relationships": relationships
            }

    def _clear_graph(self) -> None:
        """Clear all data from the Neo4j graph."""
        print("Clearing existing graph data...")
        with self.driver.session(database=self.neo4j_database) as session:
            session.run("MATCH (n) DETACH DELETE n")
        print("Graph cleared")

    def close(self) -> None:
        """Close the Neo4j driver connection."""
        if self.driver:
            self.driver.close()

    def __del__(self):
        """Cleanup on deletion."""
        self.close()
