from era_cutoff.detector import fold_ascii, normalize


def test_generator_typography_is_folded_to_ascii():
    t = "A homotopy‑theoretic construction – see 3–5 — and a−b here​."
    out = fold_ascii(t)
    assert out == "A homotopy-theoretic construction -- see 3--5 --- and a-b here."
    assert out.isascii()


def test_human_latex_conventions_and_accents_unchanged():
    t = "Schrödinger operators --- see pp. 3--5 and a-b."
    assert fold_ascii(t) == t


def test_em_dash_matches_human_latex_form():
    assert fold_ascii("x—y") == "x---y" == fold_ascii("x---y")


def test_idempotent_and_applied_through_normalize_after_nfkc():
    t = "gpt‑oss writes this — and “quotes”"
    once = normalize([t], mask_digits=False)[0]
    assert normalize([once], mask_digits=False)[0] == once
    assert once.isascii() and '"quotes"' in once and "---" in once


def test_digit_masking_still_applies():
    assert normalize(["In 2021– 2022"], mask_digits=True)[0] == "In 0-- 0"
