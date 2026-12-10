"""Command-line interface for a CPU sequence-alignment training pipeline."""
import argparse
from contextlib import nullcontext
import json
import sys

from .data import encode_samples,read_samples
from .fixtures import demo,generate
from .metrics import report
from .train import Model,read_checkpoint,score,step,write_checkpoint


def display(value):
    print(json.dumps(value,separators=(",",":"),ensure_ascii=False,allow_nan=False))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    commands=parser.add_subparsers(dest="command",required=True)
    fixture=commands.add_parser("fixture")
    fixture.add_argument("--samples",type=int)
    fixture.add_argument("--time",type=int,default=12)
    fixture.add_argument("--seed",type=int,default=17)
    fixture.add_argument("--width",type=int,default=4)
    fixture.add_argument("--vocab",type=int,default=5)
    for name in ("inspect","score","report","train"):
        command=commands.add_parser(name)
        command.add_argument("dataset",nargs="?",default="-")
        command.add_argument("--chunk",type=int,default=4096)
        if name!="inspect":
            command.add_argument("--model")
            command.add_argument("--seed",type=int,default=17)
            command.add_argument("--width",type=int,default=4)
            command.add_argument("--vocab",type=int,default=5)
        if name=="train":
            command.add_argument("--epochs",type=int,default=1)
            command.add_argument("--workers",type=int,default=1)
            command.add_argument("--rate",type=float,default=0.05)
            command.add_argument("--save")
    args=parser.parse_args()
    try:
        if args.command=="fixture":
            rows=demo() if args.samples is None else generate(args.seed,args.samples,args.time,args.width,args.vocab)
            for row in rows:
                sys.stdout.buffer.write(encode_samples([row]))
            return
        if args.chunk < 1:
            raise ValueError("chunk must be positive")
        source=nullcontext(sys.stdin.buffer) if args.dataset=="-" else open(args.dataset,"rb")
        with source as stream:
            rows=read_samples(stream,chunk_size=args.chunk)
            if args.command=="inspect":
                for row in rows:
                    display({"id":row.key,"frames":len(row.frames),"labels":list(row.labels),
                             "weight":row.weight,"cohort":row.cohort})
                return
            model=read_checkpoint(args.model) if args.model else Model.initialize(args.width,args.vocab,args.seed)
            if args.command=="score":
                for row in rows:
                    display(score(model,row))
            elif args.command=="report":
                display(report(score(model,row) for row in rows))
            else:
                if args.epochs<1:
                    raise ValueError("epochs must be positive")
                rows=tuple(rows)
                reports=[]
                for _ in range(args.epochs):
                    model,metrics=step(model,rows,args.workers,args.rate)
                    reports.append({"iteration":model.iteration,**metrics})
                    if args.save:
                        write_checkpoint(args.save,model)
                display({"steps":reports,"weights":model.weights,"velocity":model.velocity})
    except (ValueError,OSError,OverflowError,RuntimeError) as exc:
        print(str(exc),file=sys.stderr)
        raise SystemExit(2) from exc


if __name__=="__main__":
    main()
