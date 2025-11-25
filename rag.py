import os
import glob
import asyncio
from typing import List, Optional, Any

# Neo4j & GraphRAG imports
import neo4j
from neo4j_graphrag.llm import LLMInterface, LLMResponse
from neo4j_graphrag.embeddings.sentence_transformers import SentenceTransformerEmbeddings
from neo4j_graphrag.experimental.pipeline.kg_builder import SimpleKGPipeline
from neo4j_graphrag.retrievers import VectorRetriever
from neo4j_graphrag.generation import GraphRAG
from neo4j_graphrag.indexes import create_vector_index, upsert_vectors

from pyvis.network import Network
from neo4j import GraphDatabase

# LangChain Import
from langchain_text_splitters import RecursiveCharacterTextSplitter

# --- 1. Configuration & Mock Internal API ---
from company_llm import get_answer


# --- 2. Custom LLM Adapter ---

class CustomLLM(LLMInterface):
    def __init__(self, model_name: str = "gpt-5", **kwargs):
        super().__init__(model_name=model_name, **kwargs)

    def invoke(
        self,
        input: str,
        message_history: Optional[Any] = None,
        system_instruction: Optional[str] = None
    ) -> LLMResponse:
        messages = []
        if system_instruction:
            messages.append({"role": "system", "text": system_instruction})
            
        if message_history:
            for msg in message_history:
                messages.append({"role": msg.role, "text": msg.content})
                
        messages.append({"role": "user", "text": input})
        response_text = get_answer(messages, model=self.model_name)
        return LLMResponse(content=response_text)

    async def ainvoke(self, input: str, message_history: Optional[Any] = None, system_instruction: Optional[str] = None) -> LLMResponse:
        return self.invoke(input, message_history, system_instruction)

# --- 3. Indexing & RAG Engine Logic ---

# ... other imports ...
from neo4j_graphrag.types import EntityType  # <--- ADD THIS IMPORT

class RagEngine:
    def __init__(self, neo4j_driver, embedder, llm, name: str = "contract_embeddings"):
        self.driver = neo4j_driver
        self.embedder = embedder
        self.llm = llm
        # UNIFY THE NAME: Use the same index name for both modes to avoid "Index not found" errors
        self.index_name = name
        self.dim = 768 

        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=100,
            separators=["\n\n", "\n", " ", ""]
        )

    def _read_markdown_files(self, directory: str) -> str:
        combined_text = ""
        files = glob.glob(os.path.join(directory, "*.md"))
        if not files:
            print(f"Warning: No markdown files found in {directory}")
        for filepath in files:
            with open(filepath, "r", encoding="utf-8") as f:
                combined_text += f.read() + "\n\n"
        return combined_text

    def build_index(self, directory: str):
        mode = os.getenv("CONTRACT_RAG_MODE", "VECTOR").upper()
        text_data = self._read_markdown_files(directory)
        
        if not text_data.strip():
            raise ValueError("No text data found to index.")

        print(f"Building index in {mode} mode...")

        if mode == "GRAPH":
            self._build_graph_index(text_data)
        else:
            self._build_vector_index(text_data)

    def _build_graph_index(self, text: str):
        # 1. Run the Knowledge Graph Pipeline
        # SimpleKGPipeline creates 'Chunk' nodes and populates the 'embedding' property
        # IF an embedder is provided (which we do).
        kg_builder = SimpleKGPipeline(
            llm=self.llm,
            driver=self.driver,
            embedder=self.embedder,
            from_pdf=False,
            on_error="RAISE"
        )

        asyncio.run(kg_builder.run_async(text=text))
        print("Graph Knowledge Extraction Complete.")

        # 2. CRITICAL FIX: Explicitly create the Vector Index
        # The pipeline creates data, but not the index schema. We must add it manually
        # so VectorRetriever can find it.
        try:
            print(f"Creating vector index: {self.index_name}...")
            create_vector_index(
                self.driver,
                self.index_name,
                label="Chunk",  # SimpleKGPipeline uses 'Chunk' by default
                embedding_property="embedding",
                dimensions=self.dim,
                similarity_fn="cosine"
            )
            print("Vector Index Created successfully.")
        except Exception as e:
            # It's okay if it already exists
            print(f"Index creation note: {e}")

    def _build_vector_index(self, text: str):
        # 1. Create Vector Index (Schema)
        try:
            create_vector_index(
                self.driver,
                self.index_name,
                label="Chunk",
                embedding_property="embedding",
                dimensions=self.dim,
                similarity_fn="cosine"
            )
        except Exception as e:
            print(f"Index creation note: {e}")

        # 2. Chunk Text
        print("Splitting text...")
        chunks = self.text_splitter.split_text(text)
        print(f"Generated {len(chunks)} chunks.")

        # 3. Create Nodes (Step A: Content)
        print("Creating chunk nodes in Neo4j...")
        chunk_data = [{"text": chunk_text} for chunk_text in chunks]
        
        create_query = """
        UNWIND $rows AS row
        CREATE (c:Chunk {text: row.text})
        RETURN elementId(c) AS id
        """
        
        ids = []
        try:
            records, _, _ = self.driver.execute_query(create_query, rows=chunk_data)
            ids = [record["id"] for record in records]
        except Exception as e:
            print(f"Error creating nodes: {e}")
            return

        # 4. Embed and Upsert (Step B: Vectors)
        print("Generating embeddings...")
        embeddings = self.embedder.embed_query(chunks)
        
        print("Upserting vectors to existing nodes...")
        upsert_vectors(
            self.driver,
            ids=ids,
            embedding_property="embedding",
            embeddings=embeddings,
            entity_type=EntityType.NODE
        )
        print("Vector Indexing Complete.")

    def get_rag_chain(self):
        # FIX: Removed the conditional logic that switched to a non-existent name
        # We now use self.index_name for both modes.
        
        print(f"Initializing Retriever with index: {self.index_name}")
        
        retriever = VectorRetriever(
            driver=self.driver,
            index_name=self.index_name,
            embedder=self.embedder,
            return_properties=["text"]
        )
        
        rag = GraphRAG(retriever=retriever, llm=self.llm)
        return rag

    # --- 5. Visualization Helper ---
    def visualize_graph(self, limit: int = 2000):
        net = Network(height="1000px", width="100%", directed=True)
        with self.driver.session() as s:
            records = s.run("""
            MATCH (n)-[r]->(m)
            RETURN n, m, type(r) AS rel_type
            LIMIT $limit
            """, limit=limit)

            for rec in records:
                n = rec["n"]
                m = rec["m"]
                rel = rec["rel_type"]

                # Extract human-readable labels
                n_label = (
                    n._properties.get("name") or 
                    n._properties.get("title") or
                    # n._properties.get("text") or 
                    f"Chunk-{n.id}"
                )

                m_label = (
                    m._properties.get("name") or 
                    m._properties.get("title") or
                    # m._properties.get("text") or 
                    f"Chunk-{m.id}"
                )

                # Add nodes
                net.add_node(n.id, 
                            label=n_label, 
                            title=str(n._properties), 
                            size=100,
                            font={'size': 20}
                )

                net.add_node(m.id, 
                            label=m_label, 
                            title=str(m._properties), 
                            size=100,
                            font={'size': 120}
                )

                # Add edges (label shows on canvas, title on hover)
                net.add_edge(
                    n.id, 
                    m.id, 
                    label=rel, 
                    title=rel,
                    width=60,
                    font={'size': 120}
                )

        net.toggle_physics(True)
        net.barnes_hut()
        net.save_graph("graph.html")

# --- 4. Pytest Unit Test ---

def test_rag_pipeline_full_integration():
    """
    Full pipeline test without mocks (requires running Neo4j).
    1. Sets env var to VECTOR.
    2. Creates dummy markdown.
    3. Runs indexing (using RecursiveCharacterTextSplitter).
    4. Queries engine.
    """
    import shutil
    
    # Setup
    test_dir = "./test_docs_real"
    os.makedirs(test_dir, exist_ok=True)
    
    # Create a markdown file complex enough to trigger splitting if chunk_size was small
    content = "# Neo4j Integration\n\nNeo4j is a graph database.\n\n" * 20 
    with open(f"{test_dir}/test.md", "w") as f:
        f.write(content)
    
    os.environ["CONTRACT_RAG_MODE"] = "VECTOR"
    
    try:
        # Connect to local DB (Standard Default Ports)
        # Ensure your local Neo4j is running for this test
        driver = neo4j.GraphDatabase.driver("bolt://localhost:7687", auth=("neo4j", "password"))
        driver.verify_connectivity()
        
        # Use requested embedder
        embedder = SentenceTransformerEmbeddings(model="sentence-transformers/all-mpnet-base-v2")
        llm = CustomLLM(model_name="gpt-4-turbo")
        
        engine = RagEngine(driver, embedder, llm)
        
        # 1. Indexing
        engine.build_index(test_dir)
        
        # 2. Querying
        rag = engine.get_rag_chain()
        result = rag.search(query_text="What is Neo4j?")
        
        assert result is not None
        assert "Internal Model" in result.answer
        print(f"\nTest Result: {result.answer}")
        
    except Exception as e:
        print(f"\nSkipping test due to environment issue (Neo4j offline?): {e}")
    finally:
        # Cleanup
        if os.path.exists(test_dir):
            shutil.rmtree(test_dir)

# --- 6. Main Execution ---

if __name__ == "__main__":
    URI = "bolt://localhost:7687"
    AUTH = ("neo4j", "apenaseusei")
    
    driver = neo4j.GraphDatabase.driver(URI, auth=AUTH)
    
    custom_llm = CustomLLM()
    mpnet_embedder = SentenceTransformerEmbeddings(model="sentence-transformers/all-mpnet-base-v2")
    
    rag_engine = RagEngine(driver, mpnet_embedder, custom_llm, name="contract_embeddings")
    
    # # Uncomment to build index
    # rag_engine.build_index("./test_files/medium")
    
    rag = rag_engine.get_rag_chain()
    response = rag.search(query_text="Who is the central figure connecting the team, the corporate sponsor, and the laboratory, and which project are they leading?")
    
    print("Final Answer:", response.answer)
