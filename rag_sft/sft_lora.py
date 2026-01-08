from datasets import Dataset
import pandas as pd
from transformers import AutoTokenizer, AutoModelForCausalLM, DataCollatorForSeq2Seq, TrainingArguments, Trainer, GenerationConfig
import torch
from datasets import load_dataset

model_dir='../../autodl-tmp/Qwen/Qwen3-4B'
save_model='../../autodl-tmp/lora_weight/'
dataset = load_dataset("json", data_files="rag_sft_train.json")
tokenizer = AutoTokenizer.from_pretrained(model_dir)

def process_func(example):
    max_source_length=4096
    max_target_length=512
    messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": example['question']}
        ]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,enable_thinking=True)
    instruction = tokenizer(prompt, add_special_tokens=False, max_length=max_source_length,truncation=True)
    response = tokenizer(example['answer'], add_special_tokens=False, max_length=max_target_length,truncation=True)
    input_ids = instruction["input_ids"] + tokenizer.encode('<think>\n\n</think>\n\n')+response["input_ids"] + tokenizer.encode('<|im_end|>')
    labels = [-100] * len(instruction["input_ids"]) + tokenizer.encode('<think>\n\n</think>\n\n')+response["input_ids"] + tokenizer.encode('<|im_end|>')
    # sft Qwen3 增加thinktoken即可
    assert len(input_ids)==len(labels)
    return {
        "input_ids": input_ids,
        "labels": labels
    }
    
train_dataset = dataset.map(process_func)['train']
print(tokenizer.pad_token_id)
print(tokenizer.decode(train_dataset[0]['input_ids']))
print(tokenizer.decode(list(filter(lambda x: x != -100, train_dataset[0]["labels"]))))
#多卡训练删掉device_map="auto"
model = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=torch.bfloat16,use_cache=False)
model.enable_input_require_grads()

from peft import LoraConfig, TaskType, get_peft_model
config = LoraConfig(
    task_type=TaskType.CAUSAL_LM, 
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    r=8,
    lora_alpha=16,
    lora_dropout=0.1
)
model = get_peft_model(model, config)
print(model.print_trainable_parameters())
data_collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, 
                                        model=model, 
                                        padding=True)
args = TrainingArguments(
    output_dir=save_model, 
    per_device_train_batch_size=1,
    gradient_accumulation_steps=4,
    logging_steps=1,
    num_train_epochs=3,
    learning_rate=1e-5,
    save_strategy="epoch",
    save_total_limit=1,
    save_only_model=True,
    lr_scheduler_type="cosine",
    weight_decay=0.01,
    warmup_ratio=0.1,
    gradient_checkpointing=True,
)

trainer = Trainer(
    model=model,
    args=args,
    train_dataset=train_dataset,
    data_collator=data_collator
)
trainer.train()
