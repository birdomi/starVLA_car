"""Cosmos3EdgePolicy with framework.action_model.action_heads: one action token per step, per head an MLP encoder of
its slice of the action and an MLP decoder for it, and one head per sample (CPU, on the tiny base model of
tests/test_cosmos3_edge.py).

    PYTHONPATH=. python -m unittest tests.test_cosmos3_edge_action_heads
"""
import math
import unittest
from unittest import mock

import numpy as np
import torch

try:
    from tests import test_cosmos3_edge as base
except ImportError:  # run as a script: tests/ is the first entry of sys.path
    import test_cosmos3_edge as base

setUpModule, tearDownModule = base.setUpModule, base.tearDownModule

ACTION_DIM, HORIZON = 16, 4  # wider than one native action token (base.MAX_ACTION_DIM = 8)
HEADS = {"joint": 6, "sonic": 10}


def build(loss_heads=None, **kw):
    action_model = {"action_heads": HEADS}
    if loss_heads:
        action_model["action_loss_heads"] = loss_heads
    return base.TestFramework.build(action_dim=ACTION_DIM, action_model=action_model, **kw)


def examples(batch=2):
    return base.TestFramework.examples(batch=batch, action_dim=ACTION_DIM, horizon=HORIZON)


def generation_tokens(model):
    """Length of the generation sequence of one forward pass."""
    seen = []
    hook = model.backbone.transformer.norm_moe_gen.register_forward_hook(lambda _m, args, _out: seen.append(args[0].shape[1]))
    model(examples())
    hook.remove()
    return seen[0]


def head_parameters(wm):
    return [*wm.action_encoders.parameters(), *wm.action_decoders.parameters()]


class TestActionHeads(unittest.TestCase):
    def test_one_action_token_per_step(self):
        grouped = base.TestFramework.build(
            action_dim=ACTION_DIM, action_domain_id=[30, 29, 28], action_model={"action_group_dims": [6, 8, 2]})
        self.assertEqual(generation_tokens(grouped) - generation_tokens(build()), 2 * HORIZON)  # 3 tokens per step -> 1

    def test_an_encoder_and_a_decoder_per_head(self):
        model = build()
        wm = model.backbone
        hidden = wm.transformer.config.hidden_size
        shape = lambda mlp: (mlp[0].in_features, mlp[0].out_features, mlp[2].out_features)
        self.assertEqual({name: shape(mlp) for name, mlp in wm.action_encoders.items()},
                         {name: (width, hidden, hidden) for name, width in HEADS.items()})
        self.assertEqual({name: shape(mlp) for name, mlp in wm.action_decoders.items()},
                         {name: (hidden, hidden, width) for name, width in HEADS.items()})
        self.assertEqual(wm.action_head_slices, {"joint": (0, 6), "sonic": (6, 16)})
        self.assertEqual(model.action_loss_heads, [("joint", 0, 6, 1.0), ("sonic", 6, 16, 1.0)])  # default: the heads
        self.assertTrue(all(p.requires_grad for p in head_parameters(wm)))
        self.assertFalse(any(p.requires_grad for p in head_parameters(build(train_gen_tower=False).backbone)))

    def test_fresh_token_has_the_native_scale(self):
        wm = build().backbone
        native = float(wm.transformer.action_proj_in.fc.weight[wm.action_domain_id].detach().std()) * math.sqrt(base.MAX_ACTION_DIM)
        torch.manual_seed(0)
        with torch.no_grad():
            for name, encoder in wm.action_encoders.items():
                token = encoder(torch.randn(4096, HEADS[name]))
                self.assertAlmostEqual(float(token.pow(2).mean().sqrt()) / native, 1.0, delta=0.1)

    def test_a_sample_uses_its_own_head_only(self):
        wm = build().backbone.eval()
        inputs = wm.build_inputs(images=base.fake_images(2), instructions=base.LANGS[:2], num_action_frames=HORIZON)
        torch.manual_seed(1)
        noisy, state = torch.randn(2, HORIZON, ACTION_DIM), torch.randn(2, 5)
        run = lambda actions: wm(**inputs, noisy_actions=actions, sigma=torch.tensor([0.3, 0.7]), state=state,
                                 action_head=torch.tensor([0, 1])).action_velocity
        with torch.no_grad():
            want = run(noisy)
            other = noisy.clone()
            other[0, :, 6:] += 1.0  # sample 0 denoises "joint": its sonic slice is not read
            other[1, :, :6] += 1.0  # sample 1 denoises "sonic": its joint slice is not read
            torch.testing.assert_close(run(other), want)
            other = noisy.clone()
            other[0, :, :6] += 1.0
            got = run(other)
        self.assertGreater(float((got[0, :, :6] - want[0, :, :6]).abs().max()), 1e-4)
        torch.testing.assert_close(got[1], want[1])
        with self.assertRaisesRegex(ValueError, "action_head"):
            wm(**inputs, noisy_actions=noisy, sigma=torch.tensor([0.3, 0.7]), state=state)

    def test_training_picks_one_head_per_sample(self):
        model = build()
        batch = examples(batch=4)
        seen = []
        hook = model.backbone.register_forward_pre_hook(lambda _m, _args, kwargs: seen.append(kwargs["action_head"]), with_kwargs=True)
        for seed in range(3):
            torch.manual_seed(seed)
            model(batch)
        hook.remove()
        for heads in seen:
            self.assertEqual(sorted(heads.tolist()), [0, 0, 1, 1])  # every head equally often in a batch
        self.assertGreater(len({tuple(heads.tolist()) for heads in seen}), 1)  # and not the same samples every time

        def losses(batch):
            torch.manual_seed(3)
            with mock.patch("torch.randperm", side_effect=lambda n, **kw: torch.arange(n)):  # heads 0, 1, 0, 1
                out = model(batch)
            torch.testing.assert_close(out["action_loss"].detach(), torch.tensor(out["joint_action_loss"] + out["sonic_action_loss"]))
            return out["joint_action_loss"], out["sonic_action_loss"]

        joint, sonic = losses(batch)
        changed = [dict(e, action=e["action"].copy()) for e in batch]
        changed[0]["action"][:, 6:] += 0.5  # the sonic targets of a sample that trains the joint head
        self.assertEqual(losses(changed), (joint, sonic))
        changed[0]["action"][:, :6] += 0.5
        joint2, sonic2 = losses(changed)
        self.assertNotEqual(joint2, joint)
        self.assertEqual(sonic2, sonic)

    def test_loss_weights_and_gradients(self):
        model = build({"joint": {"dim": 6}, "sonic": {"dim": 10, "weight": 0.0}})
        output = model(examples(batch=4))
        torch.testing.assert_close(output["action_loss"].detach(), torch.tensor(output["joint_action_loss"]), rtol=1e-6, atol=1e-6)
        output["action_loss"].backward()
        wm, tr = model.backbone, model.backbone.transformer
        grad = lambda module: sum(float(p.grad.abs().sum()) for p in module.parameters())
        self.assertGreater(grad(wm.action_encoders["joint"]), 0.0)
        self.assertGreater(grad(wm.action_decoders["joint"]), 0.0)
        self.assertEqual(grad(wm.action_encoders["sonic"]), 0.0)  # its samples have no weight in the loss
        self.assertEqual(grad(wm.action_decoders["sonic"]), 0.0)
        # the native action rows are not used; the state still enters through its row
        self.assertEqual(tr.action_proj_in.fc.weight.grad.abs().sum(dim=1).nonzero().flatten().tolist(), [31])
        self.assertFalse(tr.action_proj_out.fc.weight.requires_grad)
        self.assertTrue(all(p.grad is not None for p in model.parameters() if p.requires_grad))

    def test_heads_are_sampled_separately(self):
        model = build().eval()
        batch = examples()
        both = model.predict_action(batch)["normalized_actions"]
        self.assertEqual(both.shape, (2, HORIZON, ACTION_DIM))
        self.assertTrue(np.isfinite(both).all())

        def joint_only():
            torch.manual_seed(7)
            return model.predict_action(batch, action_head="joint")["normalized_actions"]

        want = joint_only()
        self.assertTrue(np.isfinite(want[..., :6]).all())
        self.assertTrue(np.isnan(want[..., 6:]).all())  # the other head is not sampled
        with torch.no_grad():  # the joint head does not go through the sonic encoder / decoder
            for name in ("action_encoders", "action_decoders"):
                for p in getattr(model.backbone, name)["sonic"].parameters():
                    p.zero_()
        np.testing.assert_array_equal(joint_only(), want)
        with self.assertRaisesRegex(ValueError, "action_head must be one of"):
            model.predict_action(batch, action_head="hands")

    def test_slim_checkpoint_round_trip(self):
        model = build().eval()
        with torch.no_grad():  # "train": move every trainable weight
            for p in model.parameters():
                if p.requires_grad:
                    p.add_(0.01 * torch.randn_like(p))
        state = {k: v.clone() for k, v in model.state_dict().items()}
        for key in ("backbone.action_encoders.joint.0.weight", "backbone.action_encoders.sonic.2.weight",
                    "backbone.action_decoders.joint.0.weight", "backbone.action_decoders.sonic.2.bias"):
            self.assertIn(key, state)
        batch = examples()
        torch.manual_seed(7)
        want = model.predict_action(batch)["normalized_actions"]
        other = build().eval()  # base weights and newly initialised heads
        other.load_state_dict(state, strict=True)
        torch.manual_seed(7)
        np.testing.assert_allclose(other.predict_action(batch)["normalized_actions"], want, atol=1e-6)
        state.pop("backbone.action_encoders.sonic.2.weight")
        with self.assertRaisesRegex(RuntimeError, "action_encoders.sonic"):
            build().load_state_dict(state, strict=True)

    def test_config_errors(self):
        with self.assertRaisesRegex(ValueError, "sum to action_dim"):
            base.TestFramework.build(action_dim=ACTION_DIM, action_model={"action_heads": {"joint": 6, "sonic": 9}})
        with self.assertRaisesRegex(ValueError, "exclude each other"):
            base.TestFramework.build(action_dim=ACTION_DIM, action_domain_id=[30, 29, 28], action_model={
                "action_heads": HEADS, "action_group_dims": [6, 8, 2]})
        with self.assertRaisesRegex(ValueError, "must name the action_heads"):
            build({"joint": {"dim": 8}, "sonic": {"dim": 8}})
        with self.assertRaisesRegex(ValueError, "needs framework.action_model.action_heads"):
            base.TestFramework.build().eval().predict_action(base.TestFramework.examples(batch=1), action_head="joint")


if __name__ == "__main__":
    unittest.main()
