# Adaptive rank repair

This opt-in experiment changes the task gradient of a LoRA AnchorBank ablation.
The default training module is unchanged. Use coupled in-batch InfoNCE, no
memory negatives or auxiliary losses, and one FP32 device (no DDP or AMP).

## Factory example

From the repository root, supply a local encoder directory `model`, a
**train-only** `train.jsonl` with `queries` and `content`, and `train-vectors.pt`:
a dictionary from raw training content strings to one-dimensional document
tensors. Encode each distinct content once with the same frozen base, tokenizer,
prefixes, pooling and truncation as the training job, in evaluation mode with
adapters disabled. Never use validation or test rows for mining or labels.

```python
from collections import defaultdict
from functools import partial

import torch
import torch.nn.functional as F

from experiments.adaptive_rank_repair import AdaptiveRankModule, RepairSettings, TrainRivals
from justatom.processing.prime import TrainWithContrastiveProcessor
from justatom.training.config import parse_train_config
from justatom.training.data import prepare_training_data_from_config
from justatom.training.job import TrainingJob

config = parse_train_config(
    {
        "method": "atomic",
        "experiment": {"role": "ablation"},
        "model": {"name_or_path": "model", "dtype": "float32", "lora": {"enabled": True, "bias": "none"}},
        "dataset": {"name_or_path": "train.jsonl"},
        "optimization": {"num_samples": -1},
        "objective": {"decoupled": False},
        "memory_bank": {"enabled": False, "size": 0},
        "anchor_bank": {"enabled": True, "size": 1024, "warmup_steps": 10},
        "gradient_projection": {"enabled": True, "memory_weight": 0.0},
        "runtime": {"accelerator": "cpu", "devices": 1, "precision": "32-true"},
    }
)
frozen = torch.load("train-vectors.pt", map_location="cpu", weights_only=True)
key = TrainWithContrastiveProcessor._stable_key_id
positives = defaultdict(set)
unique = {}
for pair in prepare_training_data_from_config(config):
    content = pair["content"]
    content_id = key(content)
    positives[key(pair["queries"])].add(content_id)
    unique.setdefault(content_id, frozen[content])

rivals = TrainRivals(
    F.normalize(torch.stack(list(unique.values())).float(), dim=-1),
    content_key_ids=list(unique),
    positives=positives,
)
factory = partial(AdaptiveRankModule.build, rivals=rivals, settings=RepairSettings())
job = TrainingJob(config, module_factory=factory)
# job.run()  # Start only after checking the data and settings.
```

Use the processor's integer keys **before** prefixing: `query_key_id` from the
individual query string and `content_key_id` from the content, not the chunk or
`doc_key_id`. Include **all** known train positives per query, even when using a
sampler. Supply one FP32 unit vector per unique content key in the same order as
the keys. Repeated content under different chunk IDs must share a key. An
unknown pair, duplicate key, missing positive or query with no eligible rival
is an error. The caller is responsible for split provenance and vector alignment.

The example keys exact strings, so case or whitespace variants can become false
rivals. To match experiments that normalize text, group queries and documents
separately by `' '.join(text.split()).casefold()`. For each known positive pair,
exclude every raw content key in the document group for every raw query key in
the query group. Keep the original processor keys for batch lookup.

## What changes after warmup

Once AnchorBank selects anchors, the frozen base query chooses its highest-scoring
eligible train document. For reference errors and ties only, a hinge pushes the
current **normalized InfoNCE query** toward a margin of 0.02 between the frozen
positive and rival. It reuses the same dropout sample, not the separate
deterministic student view used by the geometry KL. The hinge is averaged over
the whole microbatch and divided by 0.05. Rivals never enter the InfoNCE denominator.

Two extra first-order backward probes (no extra encoder forwards) measure the
InfoNCE and repair gradient norms over all trainable parameters, including the
learnable temperature. The detached multiplier is
`min(0.25, 0.30 * ||g|| / (||h|| + 1e-12))`. The usual AnchorBank projection
acts on the combined gradient before accumulation. This bounds the correction
relative to the raw microbatch gradient, not the AdamW step.

The standard projection skips constraints with `||∇KL||² ≤ eps`, so tiny
conflicts can remain. For the same fixed KL gradient, the repaired and original
updates still differ by at most `0.30 * ||g||` before accumulation: both use
the same non-expansive half-space projection or both skip it.

For N unique contents of dimension D and batch size B, exact search stores
O(N·D) frozen values on the device and O(B·N) temporary scores. The rival pool
is separate from the M=1024 FIFO anchors and is not saved in the checkpoint.
Keep the pool inputs and repair settings separately to reproduce the experiment.
