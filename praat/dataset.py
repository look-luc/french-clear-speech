from pathlib import Path

from datasets import Audio, Dataset


def make_combined_hf_ds():
    directory = Path("/Users/lucdenardi/Desktop/lecture_output")

    sorted_paths = sorted(directory.glob("*.wav"))
    file_paths = [str(p) for p in sorted_paths]
    file_names = [p.name for p in sorted_paths]

    dataset = Dataset.from_dict({
        "audio": file_paths,
        "file_name": file_names,
    })

    dataset = dataset.cast_column("audio", Audio())

    dataset.push_to_hub("lookitsluc1/full-french-clear-speech")

if "__main__" == __name__:
    make_combined_hf_ds()
