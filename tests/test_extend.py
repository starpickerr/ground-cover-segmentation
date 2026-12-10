import json
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

import torch

from groundcover import train as training
from groundcover.data import sha256


class ExtendTest(unittest.TestCase):
    def test_completed_run_forks_and_resumes_without_touching_parent(self):
        # Exercise the normal checkpoint/optimizer loop with a single scalar, no images or GPU.
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            parent, child = root / "parent", root / "child"
            audit = root / "audit.json"
            audit.write_text("{}")
            args = Namespace(run=parent, synthetic=root, audit=audit, smoke=None, device="cpu",
                             precision="fp32", components="", batch_size=1, workers=0, seed=42,
                             lr=.01, lr_schedule="cosine", weight_decay=0., dice_weight=0.,
                             color_jitter=0., dual_views=False, consistency_mode="none",
                             consistency_weight=0., epochs=2, save_epoch=[], resume=False,
                             tensorboard_logdir=None)
            ext = Namespace(from_run=parent, run=child, epochs=4, synthetic=root, audit=audit,
                            device="cpu", workers=0, resume=False)
            observed = []
            def batch(model, batches, device, optimizer=None, writer=None, step_offset=0, **kwargs):
                if optimizer is not None:
                    param = next(model.parameters())
                    group = optimizer.param_groups[0]
                    group["lr"] = kwargs["learning_rate"](step_offset)
                    observed.append((float(param.detach()), int(optimizer.state[param].get("step", 0)), group["lr"]))
                    optimizer.zero_grad()
                    param.sum().backward()
                    optimizer.step()
                return {"mean_dice": .9 if step_offset == 0 else .8}

            with patch.object(training, "synthetic_splits", return_value={"train": [1], "val": [1]}), \
                    patch.object(training, "loader", return_value=[None]), \
                    patch.object(training, "new_model", side_effect=lambda *a: torch.nn.Linear(1, 1, bias=False)), \
                    patch.object(training, "epoch", side_effect=batch):
                training.train(args)
                source = training.read_checkpoint(parent / "last.pt")
                hashes = {p.name: sha256(p) for p in parent.iterdir()}
                def interrupt(*a, **kw):
                    if kw.get("step_offset") == 3:
                        raise RuntimeError("interrupted during validation")
                    return batch(*a, **kw)

                with patch.object(training, "epoch", side_effect=interrupt):
                    with self.assertRaisesRegex(RuntimeError, "interrupted"):
                        training.extend(ext)
                self.assertEqual(observed[2], (float(source["model"]["weight"]), 2, observed[1][2]))
                self.assertEqual(training.read_checkpoint(child / "last.pt")["epoch"], 3)
                with self.assertRaises(FileExistsError):
                    training.extend(ext)
                ext.resume = True
                training.extend(ext)
                end = training.read_checkpoint(child / "last.pt")
                self.assertEqual(end["setup"]["continuation"]["parent_last_sha256"], hashes["last.pt"])
                self.assertEqual([e["epoch"] for e in end["history"]], [1, 2, 3, 4])
                self.assertEqual(end["best_epoch"], 1)
                self.assertEqual(training.read_checkpoint(child / "best.pt")["epoch"], 1)
                self.assertEqual(observed[-1][1:], (3, observed[1][2]))
                self.assertEqual({p.name: sha256(p) for p in parent.iterdir()}, hashes)
                ext.epochs = 5
                with self.assertRaisesRegex(ValueError, "Resume parameters differ"):
                    training.extend(ext)
                config = parent / "config.json"
                config.write_text(json.dumps({**source["setup"], "components": "m"}))
                with self.assertRaisesRegex(ValueError, "does not match"):
                    training.extend(ext)
