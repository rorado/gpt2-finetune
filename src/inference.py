from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM
)


model_path = "./my-gpt2-model-epoch-1"


tokenizer = AutoTokenizer.from_pretrained(
    model_path
)

model = AutoModelForCausalLM.from_pretrained(
    model_path
)


model.eval()


prompt = "sohaib"


inputs = tokenizer(
    prompt,
    return_tensors="pt"
)


output = model.generate(
    **inputs,
    max_length=50,
    do_sample=True,
    temperature=0.8,
    pad_token_id=tokenizer.eos_token_id
)


text = tokenizer.decode(
    output[0],
    skip_special_tokens=True
)


print(text)