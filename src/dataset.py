from datasets import load_dataset

def get_dataset(route: str = "data/train.jsonl"):
    return load_dataset(
        "json",
        data_files= route
    )
