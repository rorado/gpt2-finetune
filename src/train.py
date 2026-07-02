from transformers import (
    AutoModelForCausalLM,
    DataCollatorForLanguageModeling,
    AutoTokenizer
)

from torch.optim import AdamW
from torch.utils.data import DataLoader
import torch

from tokenizer import get_tokenizer
from dataset import get_dataset


device = "cuda" if torch.cuda.is_available() else "cpu"

model_name = "Qwen/Qwen2.5-0.5B-Instruct"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)


model.to(device)
model.train()
print("model loaded")

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

model.config.pad_token_id = tokenizer.pad_token_id


optimizer = AdamW(
    model.parameters(),
    lr=5e-5
)

dataset = get_dataset()


def tokenize(data):
    return tokenizer(
        data["text"],
        truncation=True,
        max_length=128
    )


dataset = dataset.map(
    tokenize,
    batched=True
)

dataset = dataset.remove_columns(
    ["text"]
)

data_collator = DataCollatorForLanguageModeling(
    tokenizer=tokenizer,
    mlm=False
)

loader = DataLoader(
    dataset["train"],
    batch_size=1,
    shuffle=True,
    collate_fn=data_collator
)


total_loss = 0
for step, batch in enumerate(loader):
    print("Step:", step)

    batch = {
        key: value.to(device)
        for key, value in batch.items()
    }
    print("1")

    outputs = model(**batch)
    print("2")

    loss = outputs.loss
    print("3")

    loss.backward()
    print("4")


    optimizer.step()
    print("5")

    optimizer.zero_grad()
    print("6")


save_path = "./my-qwen-model"

model.save_pretrained(
    save_path
)


tokenizer.save_pretrained(
    save_path
)


print(
    "saved:",
    save_path
)


print("training finished")
