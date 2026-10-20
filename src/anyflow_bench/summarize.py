"""Require full coverage before combining video and audio evaluation reports."""
import argparse
from pathlib import Path

from .common import ROOT, QUALITY, SEMANTIC, AUDIO_METRICS, COUNTS, finite, read_json, video_totals, write_json


def load_group(folder, metrics, dataset, smoke=False):
    results = {metric: read_json(folder / (metric + '.json')) for metric in metrics}
    if len({r['input_sha256'] for r in results.values()}) != 1:
        raise ValueError('Metric results refer to different input manifests')
    if len({r['config_sha256'] for r in results.values()}) != 1:
        raise ValueError('Metric configurations differ')
    for metric, row in results.items():
        assert row['metric'] == metric and row['dataset'] == dataset and row['status'] == 'complete'
        assert row.get('mode', 'full') == ('smoke' if smoke else 'full'), 'Smoke/full results cannot be mixed'
        indices = row['sample_indices'] if smoke else list(range(COUNTS[dataset]))
        assert indices and indices == sorted(set(indices)) and all(0 <= i < COUNTS[dataset] for i in indices)
        if dataset == 'videogen_eval':
            assert row['count'] == len(indices)
            assert [r['sample_index'] for r in row['per_sample']] == indices
        else:
            prompts = read_json(ROOT / 'prompts/eval_caption_vbench_h3.json')
            expected = sum(metric in prompts[i]['dimension'] for i in indices)
            assert row['count'] == len(row['per_sample']) == expected
            for sample in row['per_sample']:
                if sample['video_results'] is None:
                    assert metric == 'color' and sample['excluded_reason'] == 'no_colored_target_detection'
                else:
                    finite(sample['video_results'])
        for value in row['scores'].values():
            finite(value)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--video-scores', required=True, type=Path)
    parser.add_argument('--audio-scores', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--smoke', action='store_true', help='Produce a diagnostic report, not a full benchmark score')
    args = parser.parse_args()
    video = load_group(args.video_scores, QUALITY + SEMANTIC, 'vbench', smoke=args.smoke)
    audio = load_group(args.audio_scores, AUDIO_METRICS, 'videogen_eval', smoke=args.smoke)
    raw = {k: v['scores']['raw'] for k, v in video.items()}
    totals = video_totals(raw)
    report = {'protocol': 'Anyflow2-eval-v2', 'evaluation_mode': 'smoke' if args.smoke else 'full',
              'benchmark_complete': not args.smoke, 'video': {**totals, 'raw_dimensions': raw},
              'audio': {k: value for result in audio.values() for k, value in result['scores'].items()},
              'coverage': {'vbench_clips': len(next(iter(video.values()))['sample_indices']) if args.smoke else 946,
                           'videogen_eval_clips': len(next(iter(audio.values()))['sample_indices']) if args.smoke else 387,
                           'dimension_counts': {k: v['count'] for k, v in video.items()},
                           'dimension_scored_counts': {k: v.get('scored_count', v['count']) for k, v in video.items()}}}
    write_json(args.output, report)
    print(__import__('json').dumps(report, indent=2))


if __name__ == '__main__':
    main()
