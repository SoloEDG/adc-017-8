"""Linear projection and synchronized data-parallel alignment training."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import random
import tempfile

from .kernel import align


@dataclass(frozen=True)
class Model:
    weights: tuple
    velocity: tuple
    iteration: int = 0

    @property
    def vocab(self):
        return len(self.weights)

    @property
    def width(self):
        return len(self.weights[0]) - 1

    @classmethod
    def initialize(cls,width,vocab,seed):
        if width < 1 or vocab < 2:
            raise ValueError("model requires at least one feature and two symbols")
        randomize = random.Random(seed)
        return cls(tuple(tuple(randomize.uniform(-0.04,0.04) for _ in range(width+1))
                         for _ in range(vocab)),tuple((0.0,)*(width+1) for _ in range(vocab)))


def model_logits(model,frames):
    """Project frame features through the linear model to raw logits."""
    return [tuple(math.fsum((channel[0],*(weight*x for weight,x in zip(channel[1:],frame))))
                    for channel in model.weights) for frame in frames]


def align_sample(model,sample):
    if any(len(row)!=model.width for row in sample.frames):
        raise ValueError(f"sample {sample.key!r} has incompatible frame width")
    logits = model_logits(model,sample.frames)
    result=align(logits,sample.labels,vocab=model.vocab)
    if result.feasible and not math.isfinite(result.loss):
        raise ValueError(f"sample {sample.key!r} has loss outside finite report range")
    return result


def score(model,sample):
    result = align_sample(model,sample)
    return {"id":sample.key,"cohort":sample.cohort,"weight":sample.weight,
            "frames":len(sample.frames),"labels":len(sample.labels),
            "loss":result.loss if result.feasible else None,
            "probability":math.exp(-result.loss) if result.feasible else 0.0,
            "posterior":result.posterior if result.feasible else (),
            "feasible":result.feasible}


def project_gradient(model,sample,frame_gradient):
    """Reduce per-frame CTC gradient rows to the model tensor gradient.

    The reduction uses one accurate fsum per tensor cell in frame order,
    so segmented callers that supply the same per-frame term stream reproduce
    the exact gradient of a whole-sequence ``_contribution`` call.
    """
    if len(frame_gradient) != len(sample.frames):
        raise ValueError("frame gradient length must match the sample frame count")
    return tuple(
        (math.fsum(row[k] for row in frame_gradient), *(
            math.fsum(row[k]*frame[j] for row,frame in zip(frame_gradient,sample.frames))
            for j in range(model.width)))
        for k in range(model.vocab))


def frame_projection_terms(model,sample,frame_gradient,lo=0,hi=None):
    """Exact per-frame inputs consumed by :func:`project_gradient`.

    Returns one ``vocab x (width+1)`` vector per frame in [lo, hi): the
    bias term is the CTC gradient at symbol k and feature terms are the
    gradient/frame products. Concatenating segment term streams in frame
    order and reducing each cell with ``math.fsum`` is identical to the
    single whole-sequence projection.
    """
    if hi is None:
        hi=len(sample.frames)
    if not 0 <= lo <= hi <= len(sample.frames):
        raise ValueError("frame range outside the sample")
    terms=[]
    for t in range(lo,hi):
        row=frame_gradient[t]
        frame=sample.frames[t]
        terms.append(tuple(
            (row[k], *(row[k]*frame[j] for j in range(model.width)))
            for k in range(model.vocab)))
    return tuple(terms)


def reduce_terms(model,terms):
    """Reduce ordered per-frame projection terms to a model gradient."""
    count=len(terms)
    return tuple(
        tuple(math.fsum(terms[t][k][j] for t in range(count))
              for j in range(model.width+1))
        for k in range(model.vocab))


def _contribution(model,sample):
    result = align_sample(model,sample)
    if not result.feasible:
        return sample.key,sample.weight,None,()
    gradient = project_gradient(model,sample,result.gradient)
    return sample.key,sample.weight,result.loss,gradient


def _shard(job):
    model,samples = job
    return [_contribution(model,sample) for sample in samples]


def finalize_step(model,contributions,rate=0.05,momentum=0.8):
    """Publish the weighted momentum update from agreed contribution rows.

    Rows use the same ``(key, weight, loss, gradient)`` shape as
    :func:`_shard` output; rows with ``loss is None`` are unreachable.
    Ordinary and segmented resumption share this publication point, so a
    resumed run applies exactly the same update as one continuous step.
    """
    if not math.isfinite(rate) or rate<=0 or not 0<=momentum<1:
        raise ValueError("invalid optimization parameters")
    good=[row for row in contributions if row[2] is not None]
    total=math.fsum(row[1] for row in good)
    report={"used":[row[0] for row in good],
            "unreachable":[row[0] for row in contributions if row[2] is None],
            "weight":total,
            "loss":math.fsum((weight/total)*loss for _,weight,loss,_ in good) if good else None}
    if not good:
        return model,report
    velocity=tuple(tuple(
        momentum*model.velocity[k][j]+math.fsum((weight/total)*g[k][j] for _,weight,_,g in good)
        for j in range(model.width+1)) for k in range(model.vocab))
    weights=tuple(tuple(old-rate*delta for old,delta in zip(row,motion))
                  for row,motion in zip(model.weights,velocity))
    if not all(math.isfinite(cell) for tensor in (weights,velocity) for row in tensor for cell in row):
        raise ValueError("training step produced non-finite state")
    return Model(weights,velocity,model.iteration+1),report


def step(model,samples,workers=1,rate=0.05,momentum=0.8):
    """Publish an immutable step only after all complete contributions agree on the input batch."""
    if type(workers) is not int or workers<1:
        raise ValueError("positive worker count required")
    samples=tuple(samples)
    if len({sample.key for sample in samples})!=len(samples):
        raise ValueError("sample identities must be unique within a step")
    if any(not math.isfinite(row.weight) or row.weight<=0 for row in samples):
        raise ValueError("sample weights must be finite and positive")
    if workers==1 or len(samples)<=1:
        contributions=_shard((model,samples))
    else:
        size=(len(samples)+workers-1)//workers
        jobs=[(model,samples[i:i+size]) for i in range(0,len(samples),size)]
        with ProcessPoolExecutor(max_workers=len(jobs)) as pool:
            contributions=[item for shard in pool.map(_shard,jobs) for item in shard]
    return finalize_step(model,contributions,rate,momentum)


def write_checkpoint(path,model):
    """Replace a completed-step checkpoint on the same filesystem."""
    path=Path(path)
    with tempfile.NamedTemporaryFile(dir=path.parent,prefix=f".{path.name}.",delete=False,mode="w",encoding="utf-8") as handle:
        temp=Path(handle.name)
        try:
            json.dump({"format":1,"iteration":model.iteration,"weights":model.weights,"velocity":model.velocity},
                      handle,allow_nan=False,separators=(",",":"))
            handle.flush()
            os.fsync(handle.fileno())
            os.replace(temp,path)
        finally:
            temp.unlink(missing_ok=True)


def read_checkpoint(path):
    try:
        raw=json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(raw,dict) or type(raw.get("format")) is not int or raw["format"]!=1:
            raise ValueError("unknown checkpoint format")
        iteration=raw["iteration"]
        weights=tuple(tuple(row) for row in raw["weights"])
        velocity=tuple(tuple(row) for row in raw["velocity"])
        if type(iteration) is not int or iteration<0 or len(weights)<2 or len(velocity)!=len(weights):
            raise ValueError("invalid checkpoint header")
        span=len(weights[0])
        if span<2 or any(len(row)!=span for tensor in (weights,velocity) for row in tensor):
            raise ValueError("nonrectangular checkpoint tensor")
        if any(type(x) not in (int,float) or not math.isfinite(x) for tensor in (weights,velocity) for row in tensor for x in row):
            raise ValueError("non-finite checkpoint value")
        return Model(weights,velocity,iteration)
    except (KeyError,TypeError,OverflowError) as exc:
        raise ValueError("malformed checkpoint") from exc
