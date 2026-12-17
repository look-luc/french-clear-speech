import os
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd
import scipy.signal
import soundfile as sf
from datasets import Audio, Dataset, load_dataset
from dotenv import load_dotenv
from huggingface_hub import snapshot_download

load_dotenv()
hf_token = os.getenv("HUGGINGFACE_TOKEN")


def resolve_repo_dir(
    repo_id: str = "lookitsluc1/full-french-clear-speech",
    force_download: bool = False,
) -> Path:
    return Path(
        snapshot_download(
            repo_id,
            repo_type="dataset",
            max_workers=4,
            force_download=force_download,
            token=hf_token,
        )
    )

def get_audio_files(
    repo_id: str = "lookitsluc1/full-french-clear-speech",
    split: str = "train",
) -> dict[str, str]:
    ds = load_dataset(repo_id, split=split, token=hf_token)
    for col_name, feature in ds.features.items():
        if isinstance(feature, Audio):
            ds = ds.cast_column(col_name, Audio(decode=False))

    repo_dir = resolve_repo_dir(repo_id=repo_id)

    # Index all audio files present anywhere under the snapshot directory
    audio_exts = {".wav", ".flac", ".mp3", ".ogg", ".m4a"}
    indexed_by_rel: dict[str, Path] = {}
    indexed_by_name: dict[str, Path] = {}
    indexed_by_stem: dict[str, Path] = {}

    for p in repo_dir.rglob("*"):
        if p.is_file() and p.suffix.lower() in audio_exts:
            rel_str = p.relative_to(repo_dir).as_posix()
            indexed_by_rel[rel_str] = p
            indexed_by_name.setdefault(p.name, p)
            indexed_by_stem.setdefault(p.stem, p)

    audio_files: dict[str, str] = {}
    for row in ds:
        raw_name = str(row.get("file_name") or "").strip()
        audio_info = row.get("audio")
        audio_path_hint = (
            str(audio_info.get("path") or "").strip()
            if isinstance(audio_info, dict)
            else ""
        )

        matched_path: Path | None = None
        for candidate_str in (raw_name, audio_path_hint):
            if not candidate_str:
                continue
            p_cand = Path(candidate_str)
            direct = repo_dir / p_cand
            if direct.is_file():
                matched_path = direct
                break
            rel_key = p_cand.as_posix().lstrip("./")
            if rel_key in indexed_by_rel:
                matched_path = indexed_by_rel[rel_key]
                break
            if p_cand.name in indexed_by_name:
                matched_path = indexed_by_name[p_cand.name]
                break
            if p_cand.stem in indexed_by_stem:
                matched_path = indexed_by_stem[p_cand.stem]
                break

        if matched_path is not None:
            key_source = raw_name or audio_path_hint or matched_path.name
            audio_key = Path(key_source).stem
            audio_files[audio_key] = str(matched_path)

    if not audio_files:
        sample_files = [
            p.relative_to(repo_dir).as_posix()
            for p in sorted(repo_dir.rglob("*"))
            if p.is_file()
        ][:15]
        raise FileNotFoundError(
            f"No existing audio files matched in snapshot {repo_dir} for {repo_id} "
            f"(split={split}). Sample snapshot files: {sample_files}"
        )

    return audio_files

def get_data(
    processor,
    feature_extractor,
    repo_id: str = "lookitsluc1/french_cleer_speech",
):
    repo_dir = resolve_repo_dir(repo_id=repo_id)
    csv_path = repo_dir / "metadata.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"metadata.csv not found in {repo_dir}")

    df = pd.read_csv(csv_path)
    ds_train = Dataset.from_pandas(df)
    ds_test = None

    ds_train = ds_train.map(lambda x: {"audio_path": str(repo_dir / x["file_name"])})
    ds_train = ds_train.filter(lambda x: Path(x["audio_path"]).exists())
    ds_train = ds_train.select_columns(["audio_path", "file_name"])

    def prepare_dataset(batch):
        paths = []
        audio_arrays = []
        for audio_path in batch["audio_path"]:
            paths.append(audio_path)
            array, orig_sr = sf.read(audio_path)

            if array.ndim > 1:
                array = array.mean(axis=-1)

            if orig_sr != 16000:
                array = scipy.signal.resample_poly(array, 16000, orig_sr)

            audio_arrays.append(array.astype(np.float32))

        input_features = feature_extractor(
            audio_arrays,
            sampling_rate=16000,
        ).input_features

        return {
            "file_name": paths,
            "input_features": input_features,
        }

    processed_dataset_train = ds_train.map(
        prepare_dataset,
        batched=True,
        batch_size=128,
        remove_columns=cast(list[str], ds_train.column_names),
    )

    processed_dataset_test = None
    if ds_test is not None:
        processed_dataset_test = ds_test.map(
            prepare_dataset,
            batched=True,
            batch_size=128,
            remove_columns=cast(list[str], ds_test.column_names),
        )

    return processed_dataset_train, processed_dataset_test
