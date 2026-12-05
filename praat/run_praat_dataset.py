import os
import subprocess
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()
PRAAT_BIN = str(os.getenv("PRAAT_BIN"))


def run_speech_detector_cli(
    script_path: Path,
    input_dir: Path,
    *,
    file_type_index: int = 1,
    minimum_pitch: float = 75.0,
    time_step: float = 0.0,
    silence_threshold: float = -25.0,
    min_silent_duration: float = 0.25,
    min_sounding_duration: float = 0.15,
    speech_label: str = "speech",
    silence_label: str = "SIL",
    praat_bin: str = PRAAT_BIN,
) -> str:
    args = [
        file_type_index,
        minimum_pitch,
        time_step,
        silence_threshold,
        min_silent_duration,
        min_sounding_duration,
        speech_label,
        silence_label,
        str(input_dir),
    ]
    cmd = [praat_bin, "--run", str(script_path), *(str(a) for a in args)]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return proc.stdout


def run_praat_script(
    script_path: Path,
    args: list[str | int | float],
    praat_bin: str = PRAAT_BIN,
) -> subprocess.CompletedProcess[str]:
    cmd = [praat_bin, "--run", str(script_path), *(str(a) for a in args)]
    return subprocess.run(cmd, capture_output=True, text=True, check=True)


if __name__ == "__main__":
    run_speech_detector_cli(
        script_path=Path("lecture_extract.praat"),
        input_dir=Path("/Volumes/PHONLAB_2/lecture"),
        file_type_index=1,
        silence_label="SIL",
    )
    for element in ["tache", "lecture"]:
        audio_dir = Path(f"/Volumes/PHONLAB_2/{element}")
        output_dir = Path("/Volumes/PHONLAB_2/output/")

        if element == "tache":
            result = run_praat_script(
                script_path=Path("extract_audio.praat"),
                args=[2, 1, str(output_dir), str(audio_dir)],
            )
        else:
            result = run_praat_script(
                script_path=Path("extract_audio.praat"),
                args=[1, 1, str(output_dir), str(audio_dir)],
            )
        print(result.stdout)
