from transformers import pipeline

generator = pipeline(
    "text-generation",
    model="Qwen/Qwen2.5-0.5B-Instruct"
)

result = generator(
    "Who is Cristiano Ronaldo?",
    max_new_tokens=50,
    do_sample=False,
)

print(result[0]["generated_text"])