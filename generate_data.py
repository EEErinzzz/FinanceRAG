import asyncio
from dotenv import dotenv_values
from llama_index.core import Settings,StorageContext
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from tqdm.asyncio import tqdm
from llama_index.retrievers.bm25 import BM25Retriever
from llama_index.core.node_parser import (
    HierarchicalNodeParser,
    get_leaf_nodes,
)
from llama_index.vector_stores.qdrant import QdrantVectorStore
from ragfiles.transformation import CustomFilePathExtractor, CustomTitleExtractor
from llama_index.core.ingestion import IngestionPipeline
from llama_index.core.schema import Document, MetadataMode
from llama_index.core import VectorStoreIndex
from qdrant_client import QdrantClient, AsyncQdrantClient, models
from llama_index.core import SimpleDirectoryReader

def read_data(path: str = "data") -> list[Document]:
    reader = SimpleDirectoryReader(
        input_dir=path,
        recursive=True,
        required_exts=[
            ".txt",
            ".csv",
        ],
    )
    return reader.load_data()
                    
def main(): 
    COLLECTION_NAME="finance2025"    
    bge_large_embeding = HuggingFaceEmbedding(
        model_name="./xiaobu-embedding-v2",
        cache_folder="./",
        embed_batch_size=512,
    )
    Settings.embed_model = bge_large_embeding
    data = read_data("./dataset/")
    node_parser = HierarchicalNodeParser.from_defaults(chunk_sizes=[1024, 256],chunk_overlap=50)
    pipeline = IngestionPipeline(
        transformations = [
            node_parser,
            CustomTitleExtractor(metadata_mode=MetadataMode.EMBED),
            CustomFilePathExtractor(last_path_length=4, metadata_mode=MetadataMode.EMBED),
        ]
    )
    nodes = pipeline.run(documents=data,show_progress=True)
    print(len(nodes))    
    storage_context = StorageContext.from_defaults()
    storage_context.docstore.add_documents(nodes)
    storage_context.persist(persist_dir="./qdrants/bm25data")
    reindex=True
    client = QdrantClient(
        path="./qdrants/xiaobuembedding_1024_100"
    )
    vector_store = QdrantVectorStore(
            client=client,
            collection_name="finance2025",
            parallel=8,
            batch_size=512,
    )
    if reindex:
        try:
            client.delete_collection("finance2025")
        except UnexpectedResponse as e:
            print(f"Collection not found: {e}")

        try:
            client.create_collection(
                collection_name="finance2025",
                vectors_config=models.VectorParams(
                    size=1792, distance=models.Distance.DOT
                ),
            )
        except UnexpectedResponse:
            print("Collection already exists")
    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    index = VectorStoreIndex(
        nodes= get_leaf_nodes(nodes),
        storage_context=storage_context,
        show_progress=True,
    )
    
if __name__ == "__main__":
    main()

