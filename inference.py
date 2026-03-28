from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
import torch
from cfg import model_cfg
import os, json
from dotenv import load_dotenv

load_dotenv()

class LLMinference:
    def __init__(self, model_id,HF_TOKEN):
        self.model_id = model_id
        self.HF_TOKEN = HF_TOKEN
        self.model, self.tokenizer = self.initialize_model()

    def initialize_model(self):
        tokenizer = AutoTokenizer.from_pretrained(self.model_id, token=self.HF_TOKEN)
        tokenizer.pad_token = tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(
            self.model_id,
            quantization_config=BitsAndBytesConfig(
                load_in_4bit=True,
                llm_int8_enable_fp32_cpu_offload=True,
            ),
            device_map="auto",
            token=self.HF_TOKEN,
        )
        return model, tokenizer


    def generate_response(self,system_prompt,user_prompt,model,tokenizer, model_cfg):
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        inputs = tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
        ).to(model.device)

        terminators = [tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|eot_id|>")]

        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=model_cfg["max_new_tokens"],
                do_sample=model_cfg["do_sample"],
                temperature=model_cfg["temperature"],
                top_p=model_cfg["top_p"],
                repetition_penalty=model_cfg["repetition_penalty"],
                eos_token_id=terminators,
            )

        new_tokens = output_ids[0, inputs["input_ids"].shape[-1]:]
        return tokenizer.decode(new_tokens, skip_special_tokens=True)


    def run_and_save(self,system_prompt, prompts, ground_truths, model,tokenizer, model_cfg, filename):
        with open(filename, "w") as f:
            for prompt, truth in zip(prompts, ground_truths):
                response = self.generate_response(system_prompt,prompt,model,tokenizer, model_cfg)
                record = {
                    "prompt": prompt,
                    "ground_truth": truth,
                    "response": response.strip(),
                    "temperature": model_cfg["temperature"],
                    "top_p": model_cfg["top_p"],
                    "do_sample": model_cfg["do_sample"],
                }
                f.write(json.dumps(record) + "\n")
                print(f"\n[T={model_cfg['temperature']} | P={model_cfg['top_p']}]")
                print(f"  Prompt:   {prompt[:70]}...")
                print(f"  Expected: {truth}")
                print(f"  Model:    {response.strip()[:200]}")



if __name__ == "__main__":
    HF_TOKEN = os.getenv("HF_TOKEN")
    model_id = "meta-llama/Meta-Llama-3-8B-Instruct"

    user_prompts = [
        "I was 10 years old and 5 years older than my sister a decade ago. "
        "In a quarter century, I will be 5 years younger than my brother. "
        "How old are we all now?",

        "If my uncle is not my mom's brother and does not have "
        "the same mother as my dad, explain how he could be my uncle?",

        "A man is facing north. He turns 90 degrees clockwise, "
        "then 180 degrees counterclockwise, then 45 degrees clockwise. "
        "What direction is he now facing?",

        "I paid exactly $1.00 using 12 coins and no pennies. "
        "I had twice as many of one type of coin as all other types combined. "
        "What coins did I use?",

        "If the sun disappeared right now, would we know immediately? "
        "Explain in 2-3 sentences.",
    ]

    ground_truths = [
        "Me=20, brother=25, sister=15.",
        "half-brother of my dad from his dad's side",
        "Northwest. North→East→West→Northwest.",
        "8 dimes and 4 nickels. (80¢+20¢=$1.00, 8=2×4).",
        "No. Light takes ~8 minutes to reach Earth, so we wouldn't notice for ~8 minutes.",
    ]

    SYSTEM_PROMPT = (
        "Answer in one sentence maximum including the explanations, no reasoning, "
        "no step-by-step. Just the final answer descriptive answers. "
    )

    llm_inf = LLMinference(model_id, HF_TOKEN)

    baseline_cfg = {**model_cfg, "temperature": 0.6, "top_p": 0.9, "do_sample": True}
    llm_inf.run_and_save(SYSTEM_PROMPT, user_prompts, ground_truths, llm_inf.model, llm_inf.tokenizer, baseline_cfg, "b.jsonl")

    temperatures = [0.1, 0.7]
    top_ps = [0.3, 0.9]

    for temp in temperatures:
        for tp in top_ps:
            cfg = {**model_cfg, "temperature": temp, "top_p": tp, "do_sample": True}
            filename = f"c_temp{temp}_topp{tp}.jsonl"
            llm_inf.run_and_save(SYSTEM_PROMPT, user_prompts, ground_truths, llm_inf.model, llm_inf.tokenizer, cfg, filename)