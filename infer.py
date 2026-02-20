import argparse
import shutil
from pathlib import Path
from tqdm import tqdm
from demos.VidMuse_app import load_model, _do_predictions

def infer(video_dir, output_dir, topk, topp, temperature, cfg_coef):
    # Get all mp4 files under the directory (recursive)
    video_dir_path = Path(video_dir)
    output_video_dir = Path(f"{str(output_dir)}_video")
    output_audio_dir = Path(f"{str(output_dir)}_audio")
    video_files = list(video_dir_path.rglob('*.mp4'))
    output_video_dir.mkdir(parents=True, exist_ok=True)
    output_audio_dir.mkdir(parents=True, exist_ok=True)
    
    for video_path in tqdm(video_files):
        # Perform predictions and save generated files to the specified output directory
        relative_parent = video_path.relative_to(video_dir_path).parent
        output_video_subdir = output_video_dir / relative_parent
        output_audio_subdir = output_audio_dir / relative_parent
        output_video_subdir.mkdir(parents=True, exist_ok=True)
        output_audio_subdir.mkdir(parents=True, exist_ok=True)
        output_video_path = output_video_subdir / f"{video_path.stem}_output.mp4"
        output_audio_path = output_audio_subdir / f"{video_path.stem}_output.wav"
        
        # Skip if the output audio file already exists
        if output_audio_path.exists():
            print(f"Audio file already exists, skipping: {output_audio_path}")
            continue        
                
        try:
            videos, wavs = _do_predictions(
                [str(video_path)], duration=30, progress=False,
                top_k=topk, top_p=topp, temperature=temperature, cfg_coef=cfg_coef
            )
        except Exception as exc:
            print(f"Failed to process {video_path}: {exc}")
            continue

        # _do_predictions returns temp files; move across filesystems safely
        try:
            shutil.move(videos[0], output_video_path)
            shutil.move(wavs[0], output_audio_path)
        except Exception as exc:
            print(f"Failed to move outputs for {video_path}: {exc}")
            continue

        print(f"Generated video file: {output_video_path}")
        print(f"Generated audio file: {output_audio_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="VidMuse inference script")
    parser.add_argument('--model_path', type=str, required=True, help='Path to the model directory')
    parser.add_argument('--video_dir', type=str, required=True, help='Path to the input video directory')
    parser.add_argument('--output_dir', type=str, required=True, help='Path to the output directory')
    parser.add_argument('--topk', type=int, default=250, help='Top-k parameter')
    parser.add_argument('--topp', type=float, default=0.0, help='Top-p parameter')
    parser.add_argument('--temperature', type=float, default=1.0, help='Temperature parameter')
    parser.add_argument('--cfg_coef', type=float, default=3.0, help='Classifier-free guidance coefficient')

    args = parser.parse_args()
    
    load_model(args.model_path)
    infer(args.video_dir, args.output_dir, args.topk, args.topp, args.temperature, args.cfg_coef)