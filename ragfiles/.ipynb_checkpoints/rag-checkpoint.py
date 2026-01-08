from typing import List
import qdrant_client

from llama_index.core.llms.llm import LLM
from llama_index.vector_stores.qdrant import QdrantVectorStore
from llama_index.core.postprocessor.types import BaseNodePostprocessor
from llama_index.core.vector_stores import VectorStoreQuery
from llama_index.core import (
    QueryBundle,
    PromptTemplate,
    StorageContext,
    VectorStoreIndex,
)
from llama_index.core.embeddings import BaseEmbedding
from llama_index.core.retrievers import BaseRetriever
from llama_index.core.schema import NodeWithScore
from llama_index.core.base.llms.types import CompletionResponse
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from ragfiles.template import QA_TEMPLATE_NO_THINK_COT,QUERY_REWRITE_PROMPT
from llama_index.core.schema import NodeRelationship
import torch
import jieba
def chinese_tokenizer(text: str):
    return " ".join(jieba.cut_for_search(text))
    
class QdrantRetriever(BaseRetriever):
    def __init__(
        self,
        vector_store: QdrantVectorStore,
        embed_model: BaseEmbedding,
        similarity_top_k: int = 2,
    ) -> None:
        self._vector_store = vector_store
        self._embed_model = embed_model
        self._similarity_top_k = similarity_top_k
        super().__init__()

    async def _aretrieve(self, query_bundle: QueryBundle) -> List[NodeWithScore]:
        query_embedding = self._embed_model.get_query_embedding(query_bundle.query_str)
        vector_store_query = VectorStoreQuery(
            query_embedding, similarity_top_k=self._similarity_top_k
        )
        query_result = await self._vector_store.aquery(vector_store_query)

        node_with_scores = []
        for node, similarity in zip(query_result.nodes, query_result.similarities):
            node_with_scores.append(NodeWithScore(node=node, score=similarity))
        return node_with_scores

    def _retrieve(self, query_bundle: QueryBundle) -> List[NodeWithScore]:
        query_embedding = self._embed_model.get_query_embedding(query_bundle.query_str)
        vector_store_query = VectorStoreQuery(
            query_embedding, similarity_top_k=self._similarity_top_k
        )
        query_result = self._vector_store.query(vector_store_query)

        node_with_scores = []
        for node, similarity in zip(query_result.nodes, query_result.similarities):
            node_with_scores.append(NodeWithScore(node=node, score=similarity))
        return node_with_scores

model_name="../autodl-tmp/Qwen3-8B_lora"

llm = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16,
        device_map="auto",
    )
llm.config.pad_token_id = llm.config.eos_token_id
tokenizer = AutoTokenizer.from_pretrained(model_name)

def model_generate_nothink(text):
    messages = [
    {"role": "user", "content": text}
    ]
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False
    )
    model_inputs = tokenizer([text], return_tensors="pt").to(llm.device)
    generated_ids = llm.generate(
        **model_inputs,
        max_new_tokens=32768
    )
    output_ids = generated_ids[0][len(model_inputs.input_ids[0]):].tolist() 
    response = tokenizer.decode(output_ids, skip_special_tokens=True) 
    return response

def model_generate_think(text):
    messages = [
    {"role": "user", "content": text}
    ]
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=True
    )
    model_inputs = tokenizer([text], return_tensors="pt").to(llm.device)
    generated_ids = llm.generate(
        **model_inputs,
        max_new_tokens=32768
    )
    output_ids = generated_ids[0][len(model_inputs.input_ids[0]):].tolist() 
    response = tokenizer.decode(output_ids, skip_special_tokens=True) 
    return response
    
def generation_with_knowledge_retrieval_local(
    query_str_input,
    category,
    retriever,
    bm25_retriever,
    storage_context,
    reranker: BaseNodePostprocessor | None = None,
) -> CompletionResponse:
    
    QUERY_REWRITE_PROMPT_input = QUERY_REWRITE_PROMPT.format(query_str=query_str_input)
    rewrite_query_str = model_generate_nothink(QUERY_REWRITE_PROMPT_input)
    
    rewrite_split = []
    try:
        print(rewrite_query_str)
        rewrite_split = rewrite_query_str.strip().split("[next]")
    except:
        print("解析失败："+rewrite_query_str)
        
    print("问题")
    print(query_str_input)
    print("用户问题泛化多条query")
    print(str(rewrite_split))
    
    node_with_scores=[]
    node_id_children_clear=[]
    #多路召回过滤合并结果
    for query_strs in rewrite_split:
        if query_strs=='':
            continue
        query_bundle = QueryBundle(query_str=query_strs.strip())
        node_with_scores_bge =  retriever._retrieve(query_bundle)
        node_with_scores_bm25 = bm25_retriever.retrieve(chinese_tokenizer(query_strs.strip()))
        print(len(node_with_scores_bge))
        for node in node_with_scores_bm25:
            # print("bm25",node.score)
            if node.node.node_id not in node_id_children_clear:
                node_id_children_clear.append(node.node.node_id)
                node_with_scores.append(node)
        for node in node_with_scores_bge:
            # print(node.node,node.score)
            if node.node.node_id not in node_id_children_clear:
                node_id_children_clear.append(node.node.node_id)
                node_with_scores.append(node) 
    print(len(node_with_scores))

    #重排序
    if reranker:
        node_with_reranker = reranker.postprocess_nodes(node_with_scores, query_bundle)

    #重复父块过滤
    node_with_filter = []
    node_id_parent_clear=[]
    for node in node_with_reranker:
        if NodeRelationship.PARENT in node.node.relationships:
            node.node.text = storage_context.docstore.get_node(node.node.relationships[NodeRelationship.PARENT].node_id).text
        if node.node.parent_node.node_id not in node_id_parent_clear:
            node_id_parent_clear.append(node.node.parent_node.node_id)
            node_with_filter.append(node)
            
    print(len(node_with_filter))
    context_str_list = [f"|知识点{i+1}|"+node.text for i,node in enumerate(node_with_filter)]           
    context_str = "\n".join(context_str_list)
    context_str_jieduan = context_str
    fmt_qa_prompt = QA_TEMPLATE_NO_THINK_COT.format(
            context_str=context_str_jieduan, query_str=query_str_input
        )
    print(len(context_str), len(fmt_qa_prompt))
    response = model_generate_nothink(fmt_qa_prompt)
    return response, context_str_list
