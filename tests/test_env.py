import firing_pin_env as env


def fit_probe(section):
    return next(p for p in section.probes if p.name == "Fit check")


def test_doesnt_fit_message_renders(fake_torch):
    # Regression: the fix text used to format a str with :.1f and crash.
    fake_torch(vram_gib=[16])
    section = env.Section("MEMORY")
    env.probe_memory_budget(section, "13b", "bf16", training=True)

    probe = fit_probe(section)
    assert probe.status == "ERROR"
    assert "EXCEEDS" in probe.message
    assert "4-bit QLoRA" in probe.fix
    env.format_terminal([section])  # must not raise


def test_doesnt_fit_at_4bit_skips_qlora_hint(fake_torch):
    fake_torch(vram_gib=[8])
    section = env.Section("MEMORY")
    env.probe_memory_budget(section, "70b", "4bit", training=True)

    probe = fit_probe(section)
    assert probe.status == "ERROR"
    assert "QLoRA" not in probe.fix


def test_fits(fake_torch):
    fake_torch(vram_gib=[80, 80])
    section = env.Section("MEMORY")
    env.probe_memory_budget(section, "7b", "4bit", training=True)
    assert fit_probe(section).status == "OK"


def test_vram_fix_hint_savings():
    hint = env.vram_fix_hint(7_000_000_000, env.DTYPE_BYTES["bf16"])
    # 7B params x (2.0 - 0.5) bytes = 10.5e9 bytes = 9.8 GiB
    assert "saves ~9.8 GiB" in hint
