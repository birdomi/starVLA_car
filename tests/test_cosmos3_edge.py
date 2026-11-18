"""Unit tests of the Cosmos3-Edge world-model wrapper (Cosmos3Edge.py) and the Cosmos3EdgePolicy framework (CPU, no
pretrained weights: a tiny random Cosmos3OmniTransformer + Wan VAE saved in the base model's folder layout).

    PYTHONPATH=. python tests/test_cosmos3_edge.py        (unittest runner)

Only the text tokenizer is the real one: text_tokenizer/ of a local nvidia/Cosmos3-Edge ($COSMOS3_EDGE_PATH,
playground/Pretrained_models/nvidia/Cosmos3-Edge or the Hugging Face cache). Without it the tests are skipped.
"""
import copy
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch
from omegaconf import OmegaConf
from PIL import Image

from starVLA.model.modules.world_model._vendor import cosmos3_transformer_cls
from starVLA.model.modules.world_model.Cosmos3Edge import Cosmos3EdgeOutput, _Cosmos3Edge_Interface, is_gen_tower_param

MAX_ACTION_DIM, LATENT_C, VIEW = 8, 4, 64  # action token width, VAE latent channels, pixels per camera view
BASE = None  # the tiny base model's folder (setUpModule)
_TMP = None


def _tokenizer_dir():
    for root in (os.environ.get("COSMOS3_EDGE_PATH"), "playground/Pretrained_models/nvidia/Cosmos3-Edge"):
        if root and (Path(root) / "text_tokenizer").is_dir():
            return Path(root) / "text_tokenizer"
    try:
        from huggingface_hub import snapshot_download

        root = snapshot_download("nvidia/Cosmos3-Edge", allow_patterns=["text_tokenizer/*"], local_files_only=True)
        return Path(root) / "text_tokenizer"
    except Exception:
        return None


def setUpModule():
    """A Cosmos3-Edge-shaped base model (relu2 MLPs, Nemotron norms, k_norm_und_for_gen) with 2 layers of width 64."""
    global BASE, _TMP
    tok = _tokenizer_dir()
    if tok is None:
        raise unittest.SkipTest("no local nvidia/Cosmos3-Edge text_tokenizer (set COSMOS3_EDGE_PATH)")
    from diffusers import AutoencoderKLWan

    torch.manual_seed(0)
    _TMP = tempfile.TemporaryDirectory()
    BASE = Path(_TMP.name) / "Cosmos3-Edge-tiny"
    transformer = cosmos3_transformer_cls()(
        hidden_size=64, head_dim=32, num_attention_heads=4, num_key_value_heads=2, intermediate_size=96,
        num_hidden_layers=2, latent_channel=LATENT_C, patch_latent_dim=4 * LATENT_C, latent_patch_size=2,
        vocab_size=131072, action_gen=True, action_dim=MAX_ACTION_DIM, hidden_act="relu2", qk_norm_for_text=False,
        use_und_k_norm_for_gen=True, rope_axes_dim=[6, 5, 5], rms_norm_eps=1e-5)
    with torch.no_grad():  # zero-initialised in the class; non-zero here so the tests see it
        transformer.action_modality_embed.normal_()
    transformer.save_pretrained(BASE / "transformer")
    AutoencoderKLWan(
        base_dim=8, decoder_base_dim=8, z_dim=LATENT_C, dim_mult=[1, 2, 4, 4], num_res_blocks=1, attn_scales=[],
        temperal_downsample=[False, True, True], is_residual=True, in_channels=12, out_channels=12, patch_size=2,
        scale_factor_temporal=4, scale_factor_spatial=16, latents_mean=[0.1, -0.2, 0.0, 0.3],
        latents_std=[1.0, 2.0, 0.5, 1.5]).save_pretrained(BASE / "vae")
    shutil.copytree(tok, BASE / "text_tokenizer")


def tearDownModule():
    if _TMP is not None:
        _TMP.cleanup()


def make_cfg(action_dim=6, state_dim=5, horizon=4, action_model=None, **world_model):
    return OmegaConf.create({
        "framework": {
            "name": "Cosmos3EdgePolicy",
            "world_model": {"base_wm": str(BASE), "image_size": [VIEW, VIEW], "fps": 10, **world_model},
            "action_model": {"action_dim": action_dim, "state_dim": state_dim, "action_horizon": horizon,
                             **(action_model or {})},
        },
        "datasets": {"vla_data": {"obs_image_size": [VIEW, VIEW]}},
    })


def fake_images(batch, views=2, seed=0):
    rng = np.random.default_rng(seed)
    return [[Image.fromarray(rng.integers(0, 255, (48, 80, 3), dtype=np.uint8)) for _ in range(views)]
            for _ in range(batch)]


LANGS = ["Open the microwave.", "Pick up the triangular kimbap from the table and put it into the microwave", "Wait"]


def reference_model(wrapper):
    """The wrapper's transformer with diffusers' own one-sample attention processor."""
    ref = copy.deepcopy(wrapper.transformer).eval()
    processor = sys.modules[type(ref).__module__].Cosmos3AttnProcessor
    for layer in ref.layers:
        layer.self_attn.processor = processor()
    return ref


@torch.no_grad()
def reference_forward(wrapper, ref, inputs, noisy_actions, sigma, state, b, noisy_future=None):
    """Sample b through diffusers' Cosmos3OmniTransformer.forward (it packs one sample per call), with the wrapper's
    sequence layout: text | vision (clean frame, noisy future latents) | state item (clean) | one item per action
    group (noisy). -> (action velocity [T, action_dim], video velocity [C, n_future, h, w])."""
    n, dev = int(inputs["und_mask"][b].sum()), noisy_actions.device
    lat = inputs["vision_latents"][b:b + 1]
    n_cond = lat.shape[2]
    if noisy_future is not None:
        lat = torch.cat([lat, noisy_future[b:b + 1]], dim=2)
    p = wrapper.patch_size
    T, hp, wp = lat.shape[2], lat.shape[3] // p, lat.shape[4] // p
    nv, steps = T * hp * wp, noisy_actions.shape[1]
    groups = wrapper._action_groups(noisy_actions.shape[-1])
    has_state = int(state is not None)
    pos = wrapper._position_ids(inputs["und_mask"][b:b + 1, :n], (T, hp, wp), has_state, steps, len(groups),
                                n_cond - 1)[:, 0]
    items, shapes, domains, noisy = [], [], [], []
    if has_state:
        items.append(wrapper._pad_to_action_dim(state[b].reshape(1, -1)))
        shapes.append((1, 1, 1))
        domains.append(torch.tensor(wrapper.state_domain_id, device=dev))
        noisy.append(torch.zeros(0, dtype=torch.long, device=dev))
    for start, end, domain in groups:
        items.append(wrapper._pad_to_action_dim(noisy_actions[b, :, start:end]))
        shapes.append((steps, 1, 1))
        domains.append(torch.tensor(domain, device=dev))
        noisy.append(torch.arange(steps, device=dev))
    n_act = has_state + len(groups) * steps
    act_idx = torch.arange(n + nv, n + nv + n_act, device=dev)
    t = sigma[b] * 1000.0
    out = ref(
        input_ids=inputs["input_ids"][b, :n], text_indexes=torch.arange(n, device=dev), position_ids=pos, und_len=n,
        sequence_length=n + nv + n_act, vision_tokens=[lat], vision_token_shapes=[(T, hp, wp)],
        vision_sequence_indexes=torch.arange(n, n + nv, device=dev),
        vision_mse_loss_indexes=torch.arange(n + n_cond * hp * wp, n + nv, device=dev),
        vision_timesteps=t.expand((T - n_cond) * hp * wp),
        vision_noisy_frame_indexes=[torch.arange(n_cond, T, device=dev)],
        action_tokens=items, action_token_shapes=shapes, action_sequence_indexes=act_idx,
        action_mse_loss_indexes=act_idx[has_state:], action_timesteps=t.expand(len(groups) * steps),
        action_noisy_frame_indexes=noisy, action_domain_ids=domains)
    action = torch.cat([a[:, :end - start] for a, (start, end, _) in zip(out.action[has_state:], groups)], dim=-1)
    return action, out.sample[0][0, :, n_cond:]


def close(test, a, b, atol=2e-5):
    test.assertEqual(tuple(a.shape), tuple(b.shape))
    test.assertLess(float((a - b).abs().max()), atol)
    test.assertGreater(float(b.abs().max()), 1e-3)  # a comparison of zeros proves nothing


class TestBatchedForward(unittest.TestCase):
    """_Cosmos3Edge_Interface.forward (batched, right-padded prompts) against the diffusers forward per sample."""

    def run_case(self, action_dim, with_state=True, **world_model):
        torch.manual_seed(1)
        wm = _Cosmos3Edge_Interface(make_cfg(action_dim=action_dim, **world_model)).eval()
        ref = reference_model(wm)
        b, steps = len(LANGS), 4
        future, noisy_future, past = None, None, None
        if wm.predict_future_video:
            future = [[views for views in fake_images(4, seed=10 + i)] for i in range(b)]
        if wm.past_frames:
            past = [[views for views in fake_images(wm.past_frames, seed=30 + i)] for i in range(b)]
        inputs = wm.build_inputs(fake_images(b), LANGS, num_action_frames=steps, future_images=future, past_images=past)
        self.assertEqual(inputs["vision_latents"].shape[2], 1 + wm.past_frames // 4)  # clean frames: past + observation
        lengths = inputs["und_mask"].sum(1).tolist()
        self.assertEqual(len(set(lengths)), b)  # every prompt has its own length: 2 of the 3 rows are padded
        noisy_actions = torch.randn(b, steps, action_dim)
        sigma = torch.tensor([0.9, 0.35, 0.6])
        state = torch.randn(b, 5) if with_state else None
        if future is not None:
            noisy_future = torch.randn_like(inputs.pop("future_latents"))
        with torch.no_grad():
            out = wm(**inputs, noisy_actions=noisy_actions, sigma=sigma, state=state, noisy_future_latents=noisy_future)
        self.assertEqual(tuple(out.action_velocity.shape), (b, steps, action_dim))
        for i in range(b):
            action, video = reference_forward(wm, ref, inputs, noisy_actions, sigma, state, i, noisy_future)
            close(self, out.action_velocity[i], action)
            if noisy_future is not None:
                grid = (noisy_future.shape[2], noisy_future.shape[3] // wm.patch_size, noisy_future.shape[4] // wm.patch_size)
                close(self, wm.unpatchify(out.video_velocity[i:i + 1], grid)[0], video)
        return wm, inputs, out

    def test_state_and_action_chunk(self):
        wm, inputs, out = self.run_case(action_dim=6)
        self.assertEqual(tuple(inputs["vision_latents"].shape), (3, LATENT_C, 1, VIEW // 16, 2 * VIEW // 16))  # 2 views side by side
        self.assertEqual(out.vision_hidden.shape[1], 2 * (VIEW // 32) ** 2)  # one token per 32 x 32 pixels

    def test_without_state(self):
        self.run_case(action_dim=6, with_state=False)

    def test_wide_action_is_split_into_groups(self):
        wm, _, _ = self.run_case(action_dim=20)  # 8 + 8 + 4 dims -> 3 tokens per step, rows 30, 29, 28
        self.assertEqual(wm.action_domain_ids, [30, 29, 28])
        self.assertEqual([(s, e) for s, e, _ in wm._action_groups(20)], [(0, 8), (8, 16), (16, 20)])

    def test_listed_rows_and_pretrained_embodiment(self):
        wm, _, _ = self.run_case(action_dim=12, action_domain_id=["droid_lerobot", 21], state_domain_id="libero")
        self.assertEqual((wm.action_domain_ids, wm.state_domain_id), ([8, 21], 5))

    def test_joint_future_video(self):
        wm, _, out = self.run_case(action_dim=6, predict_future_video=True, video_fps=10)
        self.assertTrue(wm.transformer.proj_out.weight.requires_grad)
        self.assertEqual(out.video_velocity.shape[1], 2 * (VIEW // 32) ** 2)  # one future latent frame

    def test_history_frames(self):
        wm, _, out = self.run_case(action_dim=6, past_frames=4, video_fps=2.5)  # 4 past frames -> 1 more clean latent
        self.assertEqual(out.vision_hidden.shape[1], 2 * 2 * (VIEW // 32) ** 2)
        self.assertIsNone(out.video_velocity)
        self.run_case(action_dim=6, past_frames=8, predict_future_video=True, video_fps=2.5)  # history + future clip
        with self.assertRaisesRegex(ValueError, "multiple of 4"):
            _Cosmos3Edge_Interface(make_cfg(past_frames=3))

    def test_history_positions(self):
        """The clip starts at the temporal origin like a conditioning video of the base model; the state / action
        tokens (and nothing else) move to the observation, the last clean latent frame."""
        wm = _Cosmos3Edge_Interface(make_cfg(past_frames=4, predict_future_video=True, video_fps=2.5))
        mask = torch.ones(1, 7, dtype=torch.bool)
        per = (VIEW // 32) * (2 * VIEW // 32)  # tokens per latent frame (2 views)
        plain = wm._position_ids(mask, (2, VIEW // 32, 2 * VIEW // 32), 1, 4, 1)[:, 0]  # observation + future
        hist = wm._position_ids(mask, (3, VIEW // 32, 2 * VIEW // 32), 1, 4, 1, 1)[:, 0]  # past + observation + future
        latent = 24 / 2.5  # one latent frame = 4 frames at 2.5 fps = 1.6 s, in base-fps frames
        origin = 7 + wm.transformer.config.unified_3d_mrope_temporal_modality_margin
        vis_t = hist[0, 7:7 + 3 * per].reshape(3, per)
        self.assertTrue(torch.allclose(vis_t, origin + latent * torch.arange(3.0)[:, None].expand(3, per), atol=1e-2))
        self.assertTrue(torch.equal(hist[1:, 7:7 + per], plain[1:, 7:7 + per]))  # spatial ids unchanged
        self.assertTrue(torch.allclose(hist[0, -5:], plain[0, -5:] + latent, atol=1e-2))  # state + 4 actions shifted
        step = 24 / 4 / 10  # one 10 Hz control step
        self.assertTrue(torch.allclose(hist[0, -5:], origin + latent + step * torch.arange(1.0, 6.0), atol=1e-2))

    def test_padding_does_not_change_a_sample(self):
        torch.manual_seed(2)
        wm = _Cosmos3Edge_Interface(make_cfg()).eval()
        images, noisy, state = fake_images(3), torch.randn(3, 4, 6), torch.randn(3, 5)
        sigma = torch.tensor([0.2, 0.5, 0.8])
        with torch.no_grad():
            full = wm(**wm.build_inputs(images, LANGS, 4), noisy_actions=noisy, sigma=sigma, state=state)
            for i in range(3):
                one = wm(**wm.build_inputs(images[i:i + 1], LANGS[i:i + 1], 4), noisy_actions=noisy[i:i + 1],
                         sigma=sigma[i:i + 1], state=state[i:i + 1])
                close(self, full.action_velocity[i], one.action_velocity[0])

    def test_config_errors(self):
        for bad, match in [({"image_size": [60, 64]}, "multiples of 32"), ({"view_layout": "stack"}, "view_layout"),
                           ({"action_domain_id": 31}, "must all be different"),
                           ({"action_domain_id": "g1"}, "Unknown Cosmos3 embodiment")]:
            with self.assertRaisesRegex(ValueError, match):
                _Cosmos3Edge_Interface(make_cfg(**bad))
        with self.assertRaisesRegex(ValueError, "leaves no room"):
            _Cosmos3Edge_Interface(make_cfg(action_dim=20, action_domain_id=1))


class TestTrainableParts(unittest.TestCase):
    def test_towers(self):
        wm = _Cosmos3Edge_Interface(make_cfg())
        for name, p in wm.transformer.named_parameters():
            # default: generation tower trained (the video head only with predict_future_video), text tower frozen
            self.assertEqual(p.requires_grad, is_gen_tower_param(name) and not name.startswith("proj_out"), name)
        self.assertFalse(any(p.requires_grad for p in wm.vae.parameters()))
        frozen = _Cosmos3Edge_Interface(make_cfg(train_gen_tower=False))
        self.assertFalse(any(p.requires_grad for p in frozen.parameters()))

    def test_fresh_action_rows(self):
        keep = _Cosmos3Edge_Interface(make_cfg()).transformer
        fresh = _Cosmos3Edge_Interface(make_cfg(action_head_init="fresh")).transformer
        for name in ("action_proj_in", "action_proj_out"):
            a, b = getattr(keep, name), getattr(fresh, name)
            changed = (a.fc.weight != b.fc.weight).any(dim=1)
            self.assertEqual(changed.nonzero().flatten().tolist(), [30, 31])  # the action row and the state row only
            self.assertEqual(float(b.bias.weight[30:].abs().max()), 0.0)
            self.assertLess(float(b.fc.weight[30:].abs().max()), 3.0 / a.input_size ** 0.5 + 1e-6)

    def test_bf16_weights_keep_norms_and_action_rows_fp32(self):
        tr = _Cosmos3Edge_Interface(make_cfg(weights_dtype="bfloat16")).transformer
        attn = tr.layers[0].self_attn
        self.assertEqual({attn.add_q_proj.weight.dtype, tr.proj_in.weight.dtype, tr.embed_tokens.weight.dtype},
                         {torch.bfloat16})
        self.assertEqual({attn.norm_added_q.weight.dtype, tr.norm_moe_gen.weight.dtype, tr.action_proj_in.fc.weight.dtype,
                          tr.action_modality_embed.dtype}, {torch.float32})


class TestTextKVCache(unittest.TestCase):
    def test_cache_and_dropped_text_tower_match_the_full_forward(self):
        torch.manual_seed(3)
        wm = _Cosmos3Edge_Interface(make_cfg()).eval()
        inputs = wm.build_inputs(fake_images(3), LANGS, 4)
        args = dict(noisy_actions=torch.randn(3, 4, 6), sigma=torch.tensor([0.7, 0.1, 0.4]), state=torch.randn(3, 5))
        with torch.no_grad():
            full = wm(**inputs, **args)
            wm.enable_text_kv_cache()
            cached = wm(**inputs, **args)
            self.assertEqual(len(wm.text_kv_cache()), 3)
            self.assertIsNone(cached.und_hidden)
            close(self, cached.action_velocity, full.action_velocity)
            entries = wm.text_kv_cache()
            wm.drop_text_tower()
            wm.enable_text_kv_cache(entries)
            close(self, wm(**inputs, **args).action_velocity, full.action_velocity)
            other = wm.build_inputs(fake_images(1), ["Close the microwave."], 4)
            with self.assertRaises(KeyError):
                wm(**other, noisy_actions=args["noisy_actions"][:1], sigma=args["sigma"][:1], state=args["state"][:1])


class TestFramework(unittest.TestCase):
    """Cosmos3EdgePolicy on the tiny base model."""

    @staticmethod
    def build(**kw):
        from starVLA.model.framework.WM4A.Cosmos3EdgePolicy import Cosmos3Edge_Policy

        torch.manual_seed(4)
        return Cosmos3Edge_Policy(make_cfg(**kw))

    @staticmethod
    def examples(batch=3, action_dim=6, state_dim=5, horizon=4):
        rng = np.random.default_rng(5)
        return [{"image": views, "lang": LANGS[i % len(LANGS)],
                 "action": rng.uniform(-1, 1, (horizon, action_dim)).astype(np.float32),
                 "state": rng.uniform(-1, 1, (1, state_dim)).astype(np.float32)}
                for i, views in enumerate(fake_images(batch))]

    def test_forward_loss_and_gradients(self):
        model = self.build()
        loss = model(self.examples())["action_loss"]
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        tr = model.backbone.transformer
        self.assertIsNone(tr.layers[0].self_attn.to_q.weight.grad)  # text tower
        self.assertGreater(float(tr.layers[0].self_attn.add_q_proj.weight.grad.abs().sum()), 0.0)
        rows = tr.action_proj_in.fc.weight.grad.abs().sum(dim=1).nonzero().flatten().tolist()
        self.assertEqual(rows, [30, 31])  # only the configured action / state rows get a gradient
        self.assertEqual(tr.action_proj_out.fc.weight.grad.abs().sum(dim=1).nonzero().flatten().tolist(), [30])

    def test_two_action_heads_with_explicit_projection_groups(self):
        model = self.build(
            action_dim=16,
            action_domain_id=[30, 29, 28],
            action_model={
                "action_group_dims": [6, 8, 2],
                "action_loss_heads": {"joint": {"dim": 6}, "sonic": {"dim": 10, "weight": 0.3}},
            },
        )
        self.assertEqual(model.backbone._action_groups(16), [(0, 6, 30), (6, 14, 29), (14, 16, 28)])
        examples = self.examples(batch=2, action_dim=16)
        output = model(examples)
        action_loss = output["action_loss"]
        expected_loss = action_loss.new_tensor(output["joint_action_loss"] + 0.3 * output["sonic_action_loss"])
        torch.testing.assert_close(action_loss.detach(), expected_loss, rtol=1e-6, atol=1e-6)
        action_loss.backward()
        grad = model.backbone.transformer.action_proj_out.fc.weight.grad
        self.assertEqual(grad.abs().sum(1).nonzero().flatten().tolist(), [28, 29, 30])
        self.assertEqual(model.predict_action(examples)["normalized_actions"].shape, (2, 4, 16))

    def test_repeated_noise_levels_and_missing_state(self):
        model = self.build(action_model={"repeated_diffusion_steps": 3})
        self.assertTrue(torch.isfinite(model(self.examples(batch=2))["action_loss"]))
        no_state = [{k: v for k, v in ex.items() if k != "state"} for ex in self.examples(batch=2)]
        with self.assertRaisesRegex(ValueError, "use_state"):
            model(no_state)
        self.assertTrue(torch.isfinite(self.build(action_model={"use_state": False})(no_state)["action_loss"]))

    def test_predict_action(self):
        model = self.build().eval()
        examples = self.examples(batch=2)
        torch.manual_seed(6)
        a = model.predict_action(examples)["normalized_actions"]
        torch.manual_seed(6)
        b = model.predict_action(examples, num_inference_timesteps=8)["normalized_actions"]
        self.assertEqual(a.shape, (2, 4, 6))
        np.testing.assert_allclose(a, b, atol=1e-6)

    def test_sampler_integrates_the_training_velocity(self):
        """forward trains v = noise - action; with that exact velocity predict_action's Euler steps end at the action."""
        model = self.build().eval()
        x0 = torch.randn(2, 4, 6)

        def exact(self_, input_ids, und_mask, vision_latents, noisy_actions, sigma, state=None, **kw):
            # x_sigma = x0 + sigma * (noise - x0)  ->  v = (x_sigma - x0) / sigma
            return Cosmos3EdgeOutput((noisy_actions - x0) / sigma.view(-1, 1, 1), None, None, und_mask)

        with mock.patch.object(type(model.backbone), "forward", exact):
            pred = model.predict_action(self.examples(batch=2), num_inference_timesteps=5)["normalized_actions"]
        np.testing.assert_allclose(pred, x0.numpy(), atol=1e-4)

    def test_slim_checkpoint_round_trip(self):
        model = self.build().eval()
        state = model.state_dict()
        trainable = {"backbone." + n for n, p in model.backbone.named_parameters() if p.requires_grad}
        self.assertEqual(set(state), trainable)
        self.assertLess(len(state), len(dict(model.backbone.named_parameters())))
        with torch.no_grad():  # "train": move every trainable weight
            for p in model.parameters():
                if p.requires_grad:
                    p.add_(0.01 * torch.randn_like(p))
        state = {k: v.clone() for k, v in model.state_dict().items()}
        examples = self.examples(batch=2)
        torch.manual_seed(7)
        want = model.predict_action(examples)["normalized_actions"]

        other = self.build().eval()  # base weights again
        other.load_state_dict(state, strict=True)
        torch.manual_seed(7)
        np.testing.assert_allclose(other.predict_action(examples)["normalized_actions"], want, atol=1e-6)

        missing = dict(state)
        missing.pop("backbone.transformer.action_proj_out.fc.weight")
        with self.assertRaisesRegex(RuntimeError, "action_proj_out"):
            self.build().load_state_dict(missing, strict=True)
        with self.assertRaisesRegex(RuntimeError, "unexpected"):
            self.build().load_state_dict({**state, "backbone.extra": torch.zeros(1)}, strict=True)

        full = self.build(save_frozen_weights=True).state_dict()
        self.assertIn("backbone.transformer.embed_tokens.weight", full)
        self.assertIn("backbone.vae.encoder.conv_in.weight", full)


class TestJointFutureVideo(unittest.TestCase):
    """Cosmos3EdgePolicy with predict_future_video: the dataloader's future clip is denoised next to the actions."""

    STRIDE, FRAMES = 3, 4  # 4 future frames every 3 steps of the 10 Hz chunk -> 10 / 3 fps

    @classmethod
    def build(cls, **world_model):
        cfg = {"predict_future_video": True, "video_fps": 10 / cls.STRIDE, **world_model}
        return TestFramework.build(**cfg)

    @classmethod
    def examples(cls, batch=2, views=2, past=0):
        """Dataloader samples of a clip data config: past + 1 + 4 frames per camera, camera-major, with frame_offsets."""
        out = TestFramework.examples(batch=batch)
        count = past + 1 + cls.FRAMES
        for i, ex in enumerate(out):
            frames = [fake_images(views, views=count, seed=20 + i)[v] for v in range(views)]  # [V][past + 1 + n]
            ex["image"] = [img for cam in frames for img in cam]
            ex["frame_offsets"] = np.array([cls.STRIDE * (j - past) for j in range(count)] * views, dtype=np.int64)
        return out

    @staticmethod
    def deployed(examples, history=False):
        """The same observations as a robot sends them: the current frame of every camera only, or with
        ``history`` its frame buffer (the frames up to the current one, with their offsets)."""
        out = []
        for ex in examples:
            keep = [o == 0 or (history and o < 0) for o in ex["frame_offsets"]]
            new = {k: v for k, v in ex.items() if k != "frame_offsets"}
            new["image"] = [img for img, k in zip(ex["image"], keep) if k]
            if history:
                new["frame_offsets"] = ex["frame_offsets"][keep]
            out.append(new)
        return out

    def test_split_frames(self):
        model = self.build()
        examples = self.examples()
        past, current, future = model._split_frames(examples)
        self.assertIsNone(past)
        self.assertEqual((len(current), len(current[0])), (2, 2))
        self.assertEqual((len(future), len(future[0]), len(future[0][0])), (2, self.FRAMES, 2))
        self.assertIs(current[0][1], examples[0]["image"][1 + self.FRAMES])  # camera 1 at t
        self.assertIs(future[0][2][1], examples[0]["image"][1 + self.FRAMES + 3])  # camera 1, third future frame
        past, current, future = model._split_frames(self.deployed(examples))
        self.assertEqual((past, len(current[0]), future), (None, 2, None))
        examples = self.examples(past=4)
        past, current, future = model._split_frames(examples)
        self.assertEqual((len(past[0]), len(past[0][0]), len(future[0])), (4, 2, self.FRAMES))
        self.assertIs(past[0][0][1], examples[0]["image"][9])  # camera 1, the oldest frame
        self.assertIs(current[0][0], examples[0]["image"][4])  # camera 0 at t

    def test_history_with_future_video(self):
        """past_frames: 4 frames before the observation are clean conditioning frames, also at inference."""
        model = self.build(past_frames=4).eval()
        examples = self.examples(past=4)
        self.assertTrue(torch.isfinite(model(examples)["loss"]))
        past, current, future = model._clip_frames(examples, need_future=True)
        x0_video = model.backbone._encode_clips(current, future, past)[:, :, 2:]
        self.assertEqual(x0_video.shape[2], 1)
        x0_actions = torch.from_numpy(np.stack([ex["action"] for ex in examples]))
        with self.exact_velocity(model, x0_actions, x0_video):
            m = model.evaluate_future_video(examples)["metrics"]
        self.assertLess(abs(m["video_psnr"] - m["video_psnr_vae"]), 0.05)  # generated = the recorded clip's future frames
        torch.manual_seed(11)
        want = model.predict_action(examples)["normalized_actions"]
        torch.manual_seed(11)
        robot = model.predict_action(self.deployed(examples, history=True))["normalized_actions"]  # frame buffer
        np.testing.assert_allclose(robot, want, atol=1e-6)
        other = [dict(ex) for ex in self.deployed(examples, history=True)]
        for ex in other:  # a different history changes the prediction
            ex["image"] = ex["image"][::-1]
        torch.manual_seed(11)
        self.assertGreater(np.abs(model.predict_action(other)["normalized_actions"] - want).max(), 1e-4)
        with self.assertRaisesRegex(ValueError, "past_frames"):
            model.predict_action(self.deployed(examples))  # no history sent
        with self.assertRaisesRegex(ValueError, "past_frames"):
            model(self.examples())  # a clip without the past frames
        with self.assertRaisesRegex(ValueError, "past frames are at offsets"):
            self.build(past_frames=8)(examples)  # 4 past frames in the clip, 8 configured

    def test_joint_loss_and_gradients(self):
        model = self.build(video_loss_weight=0.5)
        torch.manual_seed(8)
        out = model(self.examples())
        self.assertEqual(set(out), {"action_loss", "video_loss", "loss"})
        self.assertAlmostEqual(float(out["loss"]), float(out["action_loss"]) + 0.5 * out["video_loss"], places=5)
        out["loss"].backward()
        tr = model.backbone.transformer
        self.assertGreater(float(tr.proj_out.weight.grad.abs().sum()), 0.0)  # the video head is trained
        self.assertGreater(float(tr.action_proj_out.fc.weight.grad[30].abs().sum()), 0.0)
        self.assertIn("backbone.transformer.proj_out.weight", model.state_dict())

    def test_clip_must_match_the_config(self):
        examples = self.examples()
        with self.assertRaisesRegex(ValueError, "video_fps"):
            self.build(video_fps=5)(examples)
        with self.assertRaisesRegex(ValueError, "evenly spaced"):
            self.build(future_frames=8)(examples)
        with self.assertRaisesRegex(ValueError, "emit_frame_meta"):
            self.build()(self.deployed(examples))
        with self.assertRaisesRegex(ValueError, "multiple of 4"):
            self.build(future_frames=6)
        self.assertTrue(torch.isfinite(TestFramework.build()(examples)["action_loss"]))  # action-only: clip ignored

    def test_predict_returns_future_frames(self):
        model = self.build().eval()
        examples = self.examples()
        torch.manual_seed(9)
        out = model.predict_action(examples, return_future_video=True)
        self.assertEqual(out["normalized_actions"].shape, (2, 4, 6))
        self.assertEqual((out["future_video"].shape, out["future_video"].dtype), ((2, self.FRAMES, VIEW, 2 * VIEW, 3), np.uint8))
        self.assertEqual(out["future_latents"].shape, (2, LATENT_C, 1, VIEW // 16, 2 * VIEW // 16))
        torch.manual_seed(9)
        robot = model.predict_action(self.deployed(examples))  # no clip in the input: the same chunk
        self.assertEqual(set(robot), {"normalized_actions"})
        np.testing.assert_allclose(robot["normalized_actions"], out["normalized_actions"], atol=1e-6)

    def exact_velocity(self, model, x0_actions, x0_video):
        """Backbone forward that returns the exact velocities towards the given clean actions / future latents."""
        def forward(self_, input_ids, und_mask, vision_latents, noisy_actions, sigma, state=None,
                    noisy_future_latents=None, **kw):
            s = sigma.view(-1, 1, 1)
            video = self_._patchify((noisy_future_latents - x0_video) / s.view(-1, 1, 1, 1, 1))[0]
            return Cosmos3EdgeOutput((noisy_actions - x0_actions) / s, None, None, und_mask, video_velocity=video)

        return mock.patch.object(type(model.backbone), "forward", forward)

    def test_sampler_and_decoder_reproduce_the_recorded_clip(self):
        """With the exact velocities the sampled latents are the recorded clip's, so the generated frames are the
        VAE's reconstruction of the recorded frames: the same cameras, tiles and frame order end to end."""
        model = self.build().eval()
        examples = self.examples()
        _, current, future = model._split_frames(examples)
        x0_video = model.backbone._encode_clips(current, future)[:, :, 1:]
        x0_actions = torch.from_numpy(np.stack([ex["action"] for ex in examples]))
        with self.exact_velocity(model, x0_actions, x0_video):
            out = model.predict_action(examples, return_future_video=True, num_inference_timesteps=3)
            res = model.evaluate_future_video(examples)
        np.testing.assert_allclose(out["future_latents"], x0_video.numpy(), atol=1e-4)
        np.testing.assert_allclose(out["normalized_actions"], x0_actions.numpy(), atol=1e-4)
        m = res["metrics"]
        self.assertLess(abs(m["video_psnr"] - m["video_psnr_vae"]), 0.05)
        self.assertLess(m["action_rmse"], 1e-4)
        self.assertEqual(res["grid"].shape, (2 * 2 * VIEW, (1 + self.FRAMES) * 2 * VIEW, 3))  # [recorded; generated] per example

    def test_trainer_eval_hook(self):
        model = self.build().train()
        examples = self.examples()
        with tempfile.TemporaryDirectory() as tmp:
            torch.manual_seed(10)
            want = torch.rand(3)
            torch.manual_seed(10)
            metrics = model.trainer_eval_hook(lambda: examples, step=500, output_dir=tmp)
            self.assertTrue(torch.equal(torch.rand(3), want))  # the training's random stream is untouched
            self.assertEqual(set(metrics), {"eval/video_psnr", "eval/video_psnr_copy", "eval/video_psnr_vae", "eval/action_rmse"})
            self.assertTrue(all(np.isfinite(v) for v in metrics.values()))
            self.assertTrue(model.training and model.backbone.transformer.training)
            with Image.open(Path(tmp) / "samples" / "step_0000500.png") as image:
                self.assertEqual(image.size, ((1 + self.FRAMES) * 2 * VIEW // 2, 2 * 2 * VIEW // 2))
            self.assertTrue((Path(tmp) / "samples" / "step_0000500.json").exists())
            self.assertEqual(model.trainer_eval_hook(lambda: examples, step=501, output_dir=tmp, is_main=False), {})

        def no_batch():
            raise AssertionError("an action-only model takes no eval batch")

        self.assertEqual(TestFramework.build().trainer_eval_hook(no_batch, step=1, output_dir="unused"), {})


if __name__ == "__main__":
    unittest.main()
