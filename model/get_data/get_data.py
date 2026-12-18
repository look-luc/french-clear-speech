import io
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

def resolve_repo_dir(repo_id: str = "lookitsluc1/full-french-clear-speech") -> Path:
    return Path(
        snapshot_download(
            repo_id,
            repo_type="dataset",
            max_workers=2,
            token=hf_token,
        )
    )

def _decode_audio_row(audio_item: object) -> tuple[np.ndarray, int]:
    if isinstance(audio_item, dict):
        if "array" in audio_item and audio_item["array"] is not None:
            arr = np.asarray(audio_item["array"], dtype=np.float32)
            sr = int(audio_item["sampling_rate"])
            return arr, sr
        if audio_item.get("bytes"):
            with sf.SoundFile(io.BytesIO(audio_item["bytes"])) as f:
                arr = f.read(dtype="float32", always_2d=False)
                sr = int(f.samplerate)
            return np.asarray(arr, dtype=np.float32), sr
    raise ValueError(f"Unsupported audio entry format: {type(audio_item).__name__}")

def get_audio_files(
    repo_id: str = "lookitsluc1/full-french-clear-speech",
    split: str = "train",
    decode_audio: bool = True,
) -> dict[str, np.ndarray]:
    ds = load_dataset(repo_id, split=split, token=hf_token)

    if not decode_audio:
        for col_name, feature in ds.features.items():
            if isinstance(feature, Audio):
                ds = ds.cast_column(col_name, Audio(decode=False))

    audio_map: dict[str, np.ndarray] = {}
    for idx, row in enumerate(ds):
        raw_name = str(row.get("file_name") or "").strip()
        audio_item = row.get("audio")
        audio_path_hint = (
            str(audio_item.get("path") or "").strip()
            if isinstance(audio_item, dict)
            else ""
        )
        key_source = raw_name or audio_path_hint or f"sample_{idx:05d}"
        audio_key = Path(key_source).stem

        arr, sr = _decode_audio_row(audio_item)
        if arr.ndim > 1:
            arr = np.mean(arr, axis=-1)
        if sr != 16000:
            arr = scipy.signal.resample_poly(arr, 16000, sr)

        audio_map[audio_key] = np.asarray(arr, dtype=np.float32)

    if not audio_map:
        raise FileNotFoundError(
            f"No audio samples loaded for {repo_id} (split={split}). "
            f"Available columns: {ds.column_names}"
        )

    return audio_map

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
