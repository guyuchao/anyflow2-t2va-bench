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
    args = parser.parse_args()
    result = AnyFlowBench(args.config, args.devices).evaluate(args.samples, args.output, args.model)
    print(json.dumps(result, indent=2))
