import torch
from torch.nn import functional as F

from mini_llm.attention import CausalAttention
from mini_llm.generate import generate
from mini_llm.layers import RMSNorm, SwiGLU
from mini_llm.lora import LoRALinear
from mini_llm.model import MiniLM, ModelConfig
from mini_llm.rope import apply_rope
from mini_llm.tokenizer import ByteBPE

torch.set_num_threads(2)


def tiny():
    torch.manual_seed(9)
    return MiniLM(
        ModelConfig(vocab_size=280, dim=32, layers=2, heads=4, context=24)
    ).eval()


def test_bpe_unicode_special_and_unseen_roundtrip(tmp_path):
    texts = ["hello hello world", "你好，世界！", "<eos> is literal text"]
    tokenizer = ByteBPE.train(texts, 280)
    for text in texts + ["unseen 🐉 café\n"]:
        assert tokenizer.decode(tokenizer.encode(text, True, True)) == text
    tokenizer.save(tmp_path / "bpe.json")
    assert ByteBPE.load(tmp_path / "bpe.json").encode(texts[0]) == tokenizer.encode(
        texts[0]
    )
    assert tokenizer.merges == ByteBPE.train(texts, 280).merges


def test_rope_preserves_norm_and_offset():
    x = torch.randn(2, 3, 7, 8)
    rotated = apply_rope(x)
    torch.testing.assert_close(rotated.norm(dim=-1), x.norm(dim=-1))
    torch.testing.assert_close(apply_rope(x[:, :, 4:], 4), rotated[:, :, 4:])


def test_manual_attention_matches_sdpa_and_gradients():
    torch.manual_seed(7)
    layer = CausalAttention(32, 4).double()
    x = torch.randn(2, 6, 32, dtype=torch.double, requires_grad=True)
    actual, _ = layer(x)
    q, k, v = layer.qkv(x).reshape(2, 6, 3, 4, 8).permute(2, 0, 3, 1, 4).unbind(0)
    q, k = apply_rope(q), apply_rope(k)
    reference = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    reference = layer.out(reference.transpose(1, 2).reshape(2, 6, 32))
    # Softmax is intentionally promoted to float32 in the manual implementation.
    torch.testing.assert_close(actual, reference, atol=1e-7, rtol=1e-6)
    actual.sum().backward()
    assert x.grad.isfinite().all()


def test_no_future_information_and_cache_chunk_equivalence():
    model = tiny()
    ids = torch.randint(0, 250, (2, 12))
    changed = ids.clone()
    changed[:, 7:] = 200
    full = model(ids)["logits"]
    torch.testing.assert_close(full[:, :7], model(changed)["logits"][:, :7])
    first = model(ids[:, :5], use_cache=True)
    second = model(ids[:, 5:9], cache=first["cache"], use_cache=True)
    third = model(ids[:, 9:], cache=second["cache"], use_cache=True)
    torch.testing.assert_close(
        full,
        torch.cat([first["logits"], second["logits"], third["logits"]], 1),
        atol=1e-6,
        rtol=1e-5,
    )
    assert third["cache"][0][0].shape == (2, 4, 12, 8)


def test_padding_mask_and_loss_gradients():
    model = tiny()
    ids = torch.tensor([[256, 256, 5, 7, 9]])
    result = model(ids, ids, padding_mask=ids != 256)
    assert result["logits"].shape == (1, 5, 280)
    assert torch.isfinite(result["loss"])
    result["loss"].backward()
    assert all(p.grad is None or p.grad.isfinite().all() for p in model.parameters())
    assert model.embedding.token.weight.grad[256].abs().sum() == 0


def test_rmsnorm_reference_and_swiglu_shapes():
    x = torch.randn(2, 5, 32, requires_grad=True)
    norm = RMSNorm(32)
    torch.testing.assert_close(
        norm(x), x / torch.sqrt(x.square().mean(-1, keepdim=True) + 1e-6)
    )
    result = SwiGLU(32)(x)
    assert result.shape == x.shape
    result.sum().backward()
    assert x.grad.isfinite().all()


def test_generation_cache_equal_across_context_boundary():
    model = tiny()
    ids = torch.randint(0, 250, (2, 20))
    a = generate(model, ids, 15, temperature=0, use_cache=False, eos_id=-1)
    b = generate(model, ids, 15, temperature=0, use_cache=True, eos_id=-1)
    assert torch.equal(a, b)
    for kwargs in [{"top_k": 3}, {"top_p": 0.7}, {"temperature": 0.5}]:
        assert generate(model, ids, 2, **kwargs).shape == (2, 22)


def test_lora_freezing_merge_unmerge():
    torch.manual_seed(42)
    layer = LoRALinear(torch.nn.Linear(7, 5), rank=2)
    x = torch.randn(3, 7)
    layer.B.data.normal_()
    original = layer(x)
    original.sum().backward()
    assert layer.base.weight.grad is None
    assert layer.A.grad is not None and layer.B.grad is not None
    layer.merge()
    layer.merge()
    torch.testing.assert_close(layer(x), original)
    layer.unmerge()
    layer.unmerge()
    torch.testing.assert_close(layer(x), original)
