import os
from pathlib import Path

from datasets import Audio, Dataset, concatenate_datasets, load_dataset
from dotenv import load_dotenv
from huggingface_hub import login

load_dotenv()
hf_token = os.getenv("HUGGINGFACE_TOKEN")
login(token=hf_token)

def add_filename(example):
  # example["audio"]["path"] holds the original filename/path
  return {"file_name": os.path.basename(example["audio"]["path"])}

def to_hf_ds():
    train_data = load_dataset("lookitsluc1/french_cleer_speech", split="train")
    test_data = load_dataset("lookitsluc1/french_cleer_speech", split="test")

    # Remove old columns so only clean schema remains
    audio_only_train_ds = train_data.remove_columns(["text"])
    audio_only_ds = audio_only_train_ds.cast_column("audio", Audio(sampling_rate=16000))

    audio_only_test_ds = test_data.remove_columns(["text"])
    audio_only_test_ds = audio_only_train_ds.cast_column("audio", Audio(sampling_rate=16000))

    audio_only_ds = concatenate_datasets([audio_only_ds, audio_only_test_ds])
    ds = audio_only_ds.map(add_filename)

    directory = Path("/Users/lucdenardi/Desktop/lecture_output")

    sorted_paths = sorted(directory.glob("*.wav"))
    file_paths = [str(p) for p in sorted_paths]
    file_names = [p.name for p in sorted_paths]

    dataset = Dataset.from_dict({
        "audio": file_paths,
        "file_name": file_names,
    })
    full_ds = concatenate_datasets([ds, dataset])

    full_ds = full_ds.cast_column("audio", Audio())

    full_ds.push_to_hub(
        repo_id="lookitsluc1/full_french_cleer_speech",
        private=True,
        commit_message="Upload cleaned and formatted dataset",
    )

if __name__ == "__main__":
    to_hf_ds()
