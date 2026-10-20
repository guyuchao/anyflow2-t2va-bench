"""Validate generated clips and build explicit metric metadata; no inference."""
import argparse
from fractions import Fraction
from pathlib import Path
import subprocess

from .common import ROOT, PROMPTS, audio_reference, load_config, load_prompts, read_json, sha256, write_json


def check_video(info, require_audio, width=832, height=480):
    video = next(s for s in info['streams'] if s['codec_type'] == 'video')
    if (int(video['width']), int(video['height'])) != (width, height):
        raise ValueError(f'Expected width={width}, height={height}')
    if int(video['nb_read_frames']) != 124 or Fraction(video['avg_frame_rate']) != 24:
        raise ValueError('Expected 124 frames at 24 fps')
    if require_audio:
        audio = next(s for s in info['streams'] if s['codec_type'] == 'audio')
        duration = float(audio.get('duration', info['format']['duration']))
        if abs(duration - 124 / 24) > .1:
            raise ValueError(f'Audio duration mismatch: {duration}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', required=True, choices=PROMPTS)
    parser.add_argument('--videos', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--name-by', choices=['sample_index', 'source_id'], default='sample_index')
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--smoke-indices', help='Comma-separated original sample indices; labels output as smoke only')
    args = parser.parse_args()
    config = load_config(args.config)
    rows = load_prompts(args.dataset)
    if args.smoke_indices:
        indices = [int(i) for i in args.smoke_indices.split(',')]
        if not indices or indices != sorted(set(indices)) or any(not 0 <= i < len(rows) for i in indices):
            raise ValueError('Smoke indices must be unique, increasing, and in the frozen dataset')
        rows = [rows[i] for i in indices]
    out = args.out.resolve()
    if (out / 'media.json').exists():
        raise FileExistsError('Use a new output directory for a new evaluation run')
    out.mkdir(parents=True, exist_ok=True)
    reference = read_json(ROOT / 'metadata/VBench_full_info.json') if args.dataset == 'vbench' else None
    records, infos = [], []
    for row in rows:
        i = row['sample_index']
        video = (args.videos / f'{row[args.name_by]}.mp4').resolve()
        info = __import__('json').loads(subprocess.check_output([
            config['paths']['ffprobe'], '-v', 'error', '-count_frames', '-show_streams', '-show_format',
            '-of', 'json', str(video)], text=True))
        check_video(info, require_audio=True, **config.get('video', {}))
        record = {'sample_index': i, 'seed': i, 'source_id': row['source_id'],
                  'video_path': str(video), 'video_sha256': sha256(video)}
        if args.dataset == 'vbench':
            original = reference[i]
            assert original['prompt_en'] == row['original_prompt']
            assert original['dimension'] == row['dimension']
            entry = dict(original)
            if 'human_action' in original['dimension']:
                # VBench 0.1.5 reads action labels from the filename, not prompt_en.
                folder = out / 'human_action_media' / str(i)
                folder.mkdir(parents=True, exist_ok=True)
                staged = folder / (original['prompt_en'] + '-0.mp4')
                if staged.is_symlink():
                    assert staged.resolve() == video
                else:
                    staged.symlink_to(video)
                entry['video_list'] = [str(staged)]
            else:
                entry['video_list'] = [str(video)]
            entry['sample_index'] = i
            infos.append(entry)
        else:
            audio = out / 'audio' / f'{i}.wav'
            audio.parent.mkdir(exist_ok=True)
            subprocess.run([config['paths']['ffmpeg'], '-v', 'error', '-nostdin', '-y', '-i', str(video),
                            '-map', '0:a:0', '-vn', '-c:a', 'pcm_s16le', str(audio)], check=True)
            record.update(audio_path=str(audio), audio_sha256=sha256(audio),
                          prompt_vision=row['original_prompt'], prompt_audio=audio_reference(row['prompt']))
        records.append(record)
    payload = {'video': config.get('video', {'width': 832, 'height': 480}), 'dataset': args.dataset, 'prompt_sha256': sha256(ROOT / 'prompts' / PROMPTS[args.dataset]),
               'records': records, 'mode': 'smoke' if args.smoke_indices else 'full',
               'sample_indices': [r['sample_index'] for r in rows]}
    if infos:
        write_json(out / 'vbench_full_info.json', infos)
        payload['vbench_info_sha256'] = sha256(out / 'vbench_full_info.json')
    write_json(out / 'media.json', payload)
    print(f'Prepared {len(records)} validated clips: {out / "media.json"}')


if __name__ == '__main__':
    main()
