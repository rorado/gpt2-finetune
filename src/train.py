from transformers import (
    AutoModelForCausalLM,
    DataCollatorForLanguageModeling
)

from torch.optim import AdamW
from torch.utils.data import DataLoader
import torch

from tokenizer import get_tokenizer
from dataset import get_dataset


# --------------------
# Device
# --------------------

device = "cuda" if torch.cuda.is_available() else "cpu"

print("device:", device)


# --------------------
# Load tokenizer
# --------------------

tokenizer = get_tokenizer()


# --------------------
# Load model
# --------------------

model = AutoModelForCausalLM.from_pretrained(
    "gpt2"
)

model.to(device)

model.train()

print("model loaded")


# --------------------
# Optimizer
# --------------------

optimizer = AdamW(
    model.parameters(),
    lr=5e-4
)


# --------------------
# Dataset
# --------------------

dataset = get_dataset()


# --------------------
# Tokenization
# --------------------

def tokenize(example):

    return tokenizer(
        example["text"],
        truncation=True,
        max_length=128
    )


dataset = dataset.map(
    tokenize,
    batched=True
)

# Remove original text

dataset = dataset.remove_columns(
    ["text"]
)

print("dataset", dataset)

# --------------------
# Data collator
# --------------------

data_collator = DataCollatorForLanguageModeling(
    tokenizer=tokenizer,
    mlm=False
)


# --------------------
# DataLoader
# --------------------

loader = DataLoader(
    dataset["train"],
    batch_size=1,
    shuffle=True,
    collate_fn=data_collator
)


# --------------------
# Training
# --------------------

epochs = 3


for epoch in range(epochs):

    # print("----------------")
    # print("epoch:", epoch)


    total_loss = 0


    for step, batch in enumerate(loader):

        # print(
        #     "step:",
        #     step
        # )


        # move batch to device

        batch = {
            key: value.to(device)
            for key, value in batch.items()
        }


        # forward

        outputs = model(
            **batch
        )


        loss = outputs.loss


        # print(
        #     "loss:",
        #     loss.item()
        # )


        total_loss += loss.item()


        # backward

        loss.backward()


        # update weights

        optimizer.step()


        # clear gradients

        optimizer.zero_grad()


    # print(
    #     "epoch loss:",
    #     total_loss
    # )


    # --------------------
    # Save checkpoint
    # --------------------

    save_path = f"./my-gpt2-model-epoch-{epoch}"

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