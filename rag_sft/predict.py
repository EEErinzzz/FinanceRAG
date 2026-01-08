from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
import torch
import jieba

model_name="../../autodl-tmp/Qwen3-8B_lora"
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

testA = open('./rag_sft_test.json','r').readlines()
print(len(testA))
import json

for item in testA:
    item = json.loads(item)
    ques = item['question']
    ans = item['answer']
    print(model_generate_nothink(ques))
    print(ans)

    

