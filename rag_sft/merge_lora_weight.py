from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
from peft import PeftModel

mode_path = '../../autodl-tmp/Qwen3-8B/'
lora_path = '../../autodl-tmp/lora_weight/checkpoint-459'
output_path = '../../autodl-tmp/Qwen3-8B_lora'
# 加载tokenizer
tokenizer = AutoTokenizer.from_pretrained(mode_path)
# 加载模型
model = AutoModelForCausalLM.from_pretrained(mode_path, device_map="auto",torch_dtype=torch.bfloat16)
# 加载lora权重
from peft import LoraConfig, TaskType, get_peft_model
config = LoraConfig(
    task_type=TaskType.CAUSAL_LM, 
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    inference_mode=True, 
    r=8,
    lora_alpha=16,
    lora_dropout=0.1
)
merge_model = PeftModel.from_pretrained(model, model_id=lora_path, config=config)
model = merge_model.merge_and_unload()
model.save_pretrained(output_path)
tokenizer.save_pretrained(output_path)