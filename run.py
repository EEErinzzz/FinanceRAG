import asyncio
from dotenv import dotenv_values
from llama_index.core import Settings,StorageContext
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.legacy.llms import OpenAILike as OpenAI
from qdrant_client import models
from llama_index.core.postprocessor import SentenceTransformerRerank
from ragfiles.rag import QdrantRetriever, generation_with_knowledge_retrieval_local,model_generate_nothink,model_generate_think
from llama_index.retrievers.bm25 import BM25Retriever
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.node_parser import (
    HierarchicalNodeParser,
    get_leaf_nodes,
)
from llama_index.vector_stores.qdrant import QdrantVectorStore
from llama_index.core.ingestion import IngestionPipeline
from llama_index.core.schema import Document, MetadataMode
from ragfiles.transformation import CustomFilePathExtractor, CustomTitleExtractor
from qdrant_client import QdrantClient, models, AsyncQdrantClient
import os
import time
from tqdm import tqdm
import json
from llama_index.core.schema import NodeRelationship
from ragfiles.template import QA_TEMPLATE_THINK
import jieba

def chinese_tokenizer(text: str):
    return " ".join(jieba.cut_for_search(text))
    
COLLECTION_NAME="finance2025"    
bge_large_embeding = HuggingFaceEmbedding(
        model_name="./xiaobu-embedding-v2",
        cache_folder="./",
        embed_batch_size=1024,
    )
Settings.embed_model = bge_large_embeding
lock_file = os.path.join("./qdrants/xiaobuembedding_1024_100", ".lock")
if os.path.exists(lock_file):
     os.remove(lock_file)
    
client = QdrantClient(
    path="./qdrants/xiaobuembedding_1024_100"
)
vector_store = QdrantVectorStore(
        client=client,
        collection_name="finance2025",
        parallel=8,
        batch_size=512,
)

print("load BM25 retriever")
storage_context = StorageContext.from_defaults(persist_dir="./qdrants/bm25data")
dict_list=storage_context.docstore.get_all_ref_doc_info()
nodes_list=[]
for doc_id,value in dict_list.items():
    nodes_list.extend(value.node_ids)
all_nodes = storage_context.docstore.get_nodes(nodes_list)
print(len(all_nodes))
leaf_nodes = get_leaf_nodes(all_nodes)
print(len(leaf_nodes))
print("load over")
for node in leaf_nodes:
    node.text = chinese_tokenizer(node.text)
bm25_retriever = BM25Retriever.from_defaults(nodes=leaf_nodes, similarity_top_k=10)
bge_large_retriever = QdrantRetriever(vector_store, bge_large_embeding, similarity_top_k=10)    
rerank = SentenceTransformerRerank(top_n=10, model="./bge-reranker-v2-m3")
print("Start generating answers...")

def rag_qa_local(query,category):
    response = ""
    context_str = ""
    try:
        response, context_str = generation_with_knowledge_retrieval_local(query, category, bge_large_retriever, bm25_retriever, storage_context, rerank)
        print("输出 "+response)
        answer = response.split('答案：')[1].strip()
        return answer, context_str
    except Exception as e:
        print("return answer error "+str(e))
        return response, context_str

def main():
    data = open('./测试集/dev500.json','r').readlines()
    rag_file = open('./dev_answer.json','w')
    
    choose_count=0
    answer_count=0
    count=0
    
    for item in tqdm(data):
        item = json.loads(item)
        id = item['id']
        category = item['category']
        question = item['question']
        content = item['content']
        if content!=None:
            input_data = category+'\n'+question+'\n'+content
        else:
            input_data = category+'\n'+question
            
        answer, context_str = rag_qa_local(input_data,category) 
        
        choose_list=[]
        if item['category']=="选择题":
            for choose_item in ['A','B','C','D','E','F']:
                if choose_item in answer:
                    choose_list.append(choose_item)
            if choose_list==[]:
                print("\n无法通过RAG给出正确答案走think模式推理得到答案")
                QA_TEMPLATE_WITH_THINK_input = QA_TEMPLATE_THINK.format(query_str=input_data)
                think_answer = model_generate_think(QA_TEMPLATE_WITH_THINK_input)
                jieduan_answer = think_answer.split('答案：')[1].strip()
                for choose_item in ['A','B','C','D','E','F']:
                    if choose_item in jieduan_answer:
                        choose_list.append(choose_item)
                count+=1
            answer=choose_list
            choose_count+=1
        else:
            answer_count+=1
            if answer=="":
                print("\n无法通过RAG给出正确答案走think模式推理得到答案")
                QA_TEMPLATE_WITHOUT_THINK_input = QA_TEMPLATE_WITHOUT_RAG.format(query_str=input_data)
                think_answer = model_generate_think(QA_TEMPLATE_WITHOUT_THINK_input)
                jieduan_answer = think_answer.split('答案：')[1].strip()
                answer = jieduan_answer
                count+=1
            else:
                pass
        rag_file.write(json.dumps({"id":item["id"],"answer":answer,
                               "context":context_str}, ensure_ascii=False)+'\n')
    rag_file.close()
    print("选择题"+str(choose_count),"应答题"+str(answer_count),"漏答题"+str(count))
    
if __name__ == "__main__":
    main()

        
    
