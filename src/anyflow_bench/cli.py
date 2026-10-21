"""Command line entry point for already-generated audiovisual samples."""
import argparse
import json

from .api import AnyFlowBench


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--samples', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--config', required=True)
    parser.add_argument('--model', default='model')
    parser.add_argument('--devices', nargs='+', default=['cuda:0'])
    parser.add_argument('--vbench-samples-per-prompt', type=int)
    parser.add_argument('--deterministic', action='store_true', default=None)
    args = parser.parse_args()
    result = AnyFlowBench(args.config, args.devices, vbench_samples_per_prompt=args.vbench_samples_per_prompt,
                          deterministic=args.deterministic).evaluate(args.samples, args.output, args.model)
    print(json.dumps(result, indent=2))
