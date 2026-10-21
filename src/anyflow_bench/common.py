"""Protocol constants, source mapping, and aggregation (no model imports)."""
import hashlib
import json
import math
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROMPTS = {'vbench': 'eval_caption_vbench_h3.json', 'videogen_eval': 'eval_caption_videogen_eval_h3.json'}
COUNTS = {'vbench': 946, 'videogen_eval': 387}
QUALITY = ['subject_consistency', 'background_consistency', 'motion_smoothness',
           'temporal_flickering', 'dynamic_degree', 'aesthetic_quality', 'imaging_quality']
SEMANTIC = ['object_class', 'multiple_objects', 'human_action', 'color', 'spatial_relationship',
            'scene', 'appearance_style', 'temporal_style', 'overall_consistency']
RANGES = {'subject_consistency': (.1462, 1.), 'motion_smoothness': (.706, .9975),
          'temporal_flickering': (.6293, 1.), 'background_consistency': (.2615, 1.),
          'scene': (0., .8222), 'appearance_style': (.0009, .2855),
          'temporal_style': (0., .364), 'overall_consistency': (0., .364)}
AUDIO_METRICS = ['audiobox', 'desync', 'imagebind', 'javis']


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def finite(value):
    if not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f'Invalid score: {value!r}')
    return float(value)


def mean(values):
    values = [finite(v) for v in values]
    if not values:
        raise ValueError('No scores to aggregate')
    return sum(values) / len(values)


def video_totals(raw):
    if set(raw) != set(QUALITY + SEMANTIC):
        raise ValueError('All 16 VBench dimensions are required')
    normalized = {}
    for key, value in raw.items():
        lo, hi = RANGES.get(key, (0., 1.))
        normalized[key] = (min(hi, max(lo, finite(value))) - lo) / (hi - lo)
    quality = sum(normalized[k] * (.5 if k == 'dynamic_degree' else 1.) for k in QUALITY) / 6.5
    semantic = mean([normalized[k] for k in SEMANTIC])
    return {'quality': quality, 'semantic': semantic, 'total_video_quality': .8 * quality + .2 * semantic,
            'normalized_dimensions': normalized}


def audio_reference(prompt):
    # PDMD's released strings contain literal backslash-n separators; generation text stays untouched.
    text = prompt.replace('\\n', '\n')
    sound = text.split('overall_soundscape:', 1)[1].split('non_diegetic_music:', 1)[0].strip()
    music = text.split('non_diegetic_music:', 1)[1].strip()
    return ' '.join(part for part in [sound, music] if part and part != 'N/A') or 'Silence.'


def load_prompts(dataset):
    rows = read_json(ROOT / 'prompts' / PROMPTS[dataset])
    assert len(rows) == COUNTS[dataset]
    for i, row in enumerate(rows):
        assert row['sample_index'] == row['seed'] == i
        assert (row['width'], row['height'], row['num_frames'], row['fps']) == (832, 480, 124, 24)
    return rows


def expanded_prompts(dataset, samples_per_prompt=1):
    if not isinstance(samples_per_prompt, int) or isinstance(samples_per_prompt, bool) or samples_per_prompt < 1:
        raise ValueError('samples_per_prompt must be a positive integer')
    repeats = samples_per_prompt if dataset == 'vbench' else 1
    return [dict(row, prompt_index=row['sample_index'], repeat_index=j,
                 sample_index=row['sample_index'] * repeats + j, seed=row['sample_index'] * repeats + j)
            for row in load_prompts(dataset) for j in range(repeats)]


def load_config(path):
    path = Path(path).resolve()
    config = read_json(path)
    for group in ['paths', 'python']:
        # Resolving bin/python symlinks bypasses virtualenv site-packages.
        config[group] = {k: os.path.abspath(path.parent / v) for k, v in config[group].items()}
    return config


def verify_input(path, metric, allow_smoke=False):
    payload = read_json(path)
    dataset = 'vbench' if metric in QUALITY + SEMANTIC else 'videogen_eval'
    if payload['dataset'] != dataset:
        raise ValueError(f'{metric} requires {dataset}')
    rows = payload['records']
    smoke = payload.get('mode', 'full') == 'smoke'
    if smoke != allow_smoke:
        raise ValueError('Smoke inputs require explicit --smoke; full inputs must omit it')
    repeats = payload.get('samples_per_prompt', 1)
    if not isinstance(repeats, int) or repeats < 1 or (dataset != 'vbench' and repeats != 1):
        raise ValueError('Invalid samples_per_prompt')
    count = COUNTS[dataset] * repeats
    indices = payload.get('sample_indices') if smoke else list(range(count))
    if not indices or indices != sorted(set(indices)) or any(not isinstance(i, int) or not 0 <= i < count for i in indices):
        raise ValueError('Invalid sample selection')
    if repeats > 1 and indices != [i * repeats + j for i in sorted({n // repeats for n in indices}) for j in range(repeats)]:
        raise ValueError('Every selected prompt requires all repeated samples')
    if len(rows) != len(indices) or [r['sample_index'] for r in rows] != indices:
        raise ValueError('Missing, reordered or duplicated samples')
    if payload['prompt_sha256'] != sha256(ROOT / 'prompts' / PROMPTS[dataset]):
        raise ValueError('Prompt manifest changed since preparation')
    for row in rows:
        if row.get('seed', row['sample_index']) != row['sample_index'] or row.get('prompt_index', row['sample_index']) != row['sample_index'] // repeats:
            raise ValueError('Sample seed or prompt mapping changed')
        for kind in (['video'] if dataset == 'vbench' else ['video', 'audio']):
            if sha256(row[kind + '_path']) != row[kind + '_sha256']:
                raise ValueError(f'Media changed after preparation: {row[kind + "_path"]}')
    return payload
