"""Public commands for the registered pretraining comparisons."""
import argparse
import json
import os
import sys

# Set before importing torch or BLAS-backed numpy.
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
os.environ.setdefault('OMP_NUM_THREADS', '4')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '4')
os.environ.setdefault('MKL_NUM_THREADS', '4')


def main():
    if len(sys.argv) > 1 and sys.argv[1] == 'pooled-probe2':
        from .pooled_probe2.cli import main as pooled_main
        return pooled_main(sys.argv[2:])
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    for name in ['inventory', 'prepare', 'freeze', 'report', 'audit', 'controls']:
        sub.add_parser(name)
    pilot_parser=sub.add_parser('pilot');pilot_parser.add_argument('--probe-only',action='store_true')
    from .common import config
    registered_arms = sorted(config()['arms'])
    t = sub.add_parser('train'); t.add_argument('--arm', required=True, choices=registered_arms); t.add_argument('--minutes', type=int, default=240)
    q = sub.add_parser('probe'); q.add_argument('--arm', required=True, choices=registered_arms); q.add_argument('--step', required=True, type=int)
    q.add_argument('--device', default='cuda')
    c = sub.add_parser('coordinate'); c.add_argument('--once', action='store_true')
    args = p.parse_args()
    if args.command == 'inventory':
        from .inventory import inventory
        result = inventory(); result = {k:v for k,v in result.items() if k != 'rows'}
    elif args.command == 'prepare':
        from .prepare import prepare
        result = prepare()
    elif args.command == 'freeze':
        from .common import freeze
        result = freeze(); result = {'name': result['name'], 'files': len(result['files'])}
    elif args.command == 'pilot':
        from .pilot import pilot
        result = pilot(probe_only=args.probe_only)
    elif args.command == 'train':
        from .common import verify_protocol
        verify_protocol(science=True)
        from .train import train
        result = train(args.arm, args.minutes)
    elif args.command == 'probe':
        from .common import verify_protocol
        verify_protocol(science=True)
        from .probes import probe
        result = probe(args.arm, args.step, args.device)
    elif args.command == 'controls':
        from .probes import expression_control
        result = expression_control()
    elif args.command == 'coordinate':
        from .coordinate import coordinate
        result = coordinate(once=args.once)
    elif args.command == 'report':
        from .report import report
        result = report()
    else:
        from .audit import audit
        result = audit()
    print(json.dumps(result, sort_keys=True), flush=True)


if __name__ == '__main__':
    main()
