"""学習済み yomi (LoRA) の CER を評価する。

uv run python -m warabe_yomi.evaluate outputs/yomi-qwen3-4b-lora-hira-100k
uv run python -m warabe_yomi.evaluate outputs/yomi-qwen3-4b-lora-hira-300k

評価には学習時に保存した <model_dir>/eval.jsonl を使う。train.py は件数によらず同じ評価セットを作り、
学習データとは重ならないので、100k と 300k をそのまま比べられる。
読みは英数字・記号も含めてすべてひらがな (句読点・括弧類は残す) が正解なので、それ以外の文字が残った出力は変換漏れとして数える。
"""

import argparse
import json
import time
from pathlib import Path

from warabe_yomi.text import is_hiragana_only, source_text

EOS = "<|endoftext|>"


def edit_distance(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def run(model_dir: Path, limit: int | None, batch_size: int) -> None:
    from unsloth import FastLanguageModel

    import torch

    rows = [
        json.loads(line)
        for line in (model_dir / "eval.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    if limit:
        rows = rows[:limit]
    assert all(r["completion"].endswith(EOS) for r in rows)
    refs = [r["completion"].removesuffix(EOS) for r in rows]
    assert all(is_hiragana_only(r) for r in refs)

    model, tokenizer = FastLanguageModel.from_pretrained(
        str(model_dir), max_seq_length=512, load_in_4bit=False
    )
    FastLanguageModel.for_inference(model)
    tokenizer.padding_side = "left"

    # 長さ順に並べてパディングを減らす
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]["prompt"]))
    hyps: list[str] = [""] * len(rows)
    start = time.time()
    for b in range(0, len(order), batch_size):
        idx = order[b : b + batch_size]
        enc = tokenizer(
            [rows[i]["prompt"] for i in idx], return_tensors="pt", padding=True
        ).to(model.device)
        with torch.no_grad():
            out = model.generate(
                **enc,
                max_new_tokens=256,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
        for i, o in zip(idx, out, strict=True):
            hyps[i] = tokenizer.decode(
                o[enc.input_ids.shape[1] :], skip_special_tokens=True
            )
        print(
            f"{min(b + batch_size, len(order))}/{len(order)}  {time.time() - start:.0f}s",
            flush=True,
        )

    dists = [edit_distance(h, r) for h, r in zip(hyps, refs, strict=True)]
    ref_chars = sum(len(r) for r in refs)
    result = {
        "model": str(model_dir),
        "n": len(rows),
        "cer": sum(dists) / ref_chars,
        "exact_match": sum(d == 0 for d in dists) / len(rows),
        # 変換漏れ (英数字・記号・漢字・カタカナなど、ひらがなと句読点・括弧類以外が残った出力) の割合
        "non_hiragana_rate": sum(not is_hiragana_only(h) for h in hyps) / len(rows),
        "mean_len_ratio": sum(len(h) for h in hyps) / ref_chars,
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))

    (model_dir / "cer_result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    worst = sorted(range(len(rows)), key=lambda i: dists[i], reverse=True)
    with (model_dir / "cer_predictions.jsonl").open("w", encoding="utf-8") as f:
        for i in worst:
            rec = {
                "dist": dists[i],
                "src": source_text(rows[i]["prompt"]),
                "ref": refs[i],
                "hyp": hyps[i],
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"saved: {model_dir}/cer_result.json, cer_predictions.jsonl (誤りの大きい順)")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    run(args.model_dir, args.limit, args.batch_size)


# CER の計算部分の確認
assert edit_distance("", "") == 0
assert edit_distance("かな", "かな") == 0
assert edit_distance("かな", "かの") == 1
assert edit_distance("あいう", "あう") == 1
assert edit_distance("", "あい") == 2

if __name__ == "__main__":
    main()
