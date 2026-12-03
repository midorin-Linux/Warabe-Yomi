"""Qwen3-4B-Base を LoRA で「漢字かな交じり文 → ひらがな」に学習する。

uv run python -m warabe_yomi.train --n-samples 100000
uv run python -m warabe_yomi.train --n-samples 300000

読みは英語・URL・固有名詞・英数字・記号も含めてすべてひらがなにする。句読点・括弧類だけはそのまま残す
(例: "We look forward to having" → "うぃー るっく ふぉわーど とぅ はびんぐ"、"50%" → "ごじゅっぱーせんと")。
データセットの読みに残った英単語は CMUdict の発音で (english.py)、記号は対応表で (text.py) 読みに置き換える。
それでも英数字や記号が残る例は、学習にも評価にも使わない。

評価セットは件数によらず同じ N_EVAL 件 (シャッフル後の先頭) で、学習データとは重ならない。
"""

from unsloth import FastLanguageModel

import argparse
import json
from pathlib import Path

from datasets import Dataset, DatasetDict, load_dataset
from transformers import TrainerCallback
from trl import SFTConfig, SFTTrainer

from warabe_yomi.english import read_english
from warabe_yomi.text import (
    PROMPT_HEAD,
    PROMPT_TAIL,
    is_hiragana_only,
    kata2hira,
    prompt,
    read_symbols,
)

MODEL = "Qwen/Qwen3-4B-Base"
DATASET = "Miwa-Keita/zenz-v2.5-dataset"
N_EVAL = 2_000
MAX_LENGTH = 256
# 正しく学習できること (eval_loss が下がる・生成が EOS で止まる) を確認してから True にする
PACKING = True
LOGGING_STEPS = 20
EVAL_STEPS = 100


def output_dir(n_samples: int) -> str:
    return f"outputs/yomi-qwen3-4b-lora-hira-{n_samples // 1000}k"


class MetricsLogger(TrainerCallback):
    """loss / eval_loss などの計測結果を標準出力と metrics.jsonl に出力する。"""

    def __init__(self, path: str) -> None:
        self.path = Path(path)

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs:
            return
        record = {"step": state.global_step, **logs}
        print("[metrics]", json.dumps(record, ensure_ascii=False), flush=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def complete_reading(reading: str) -> str:
    """データセットの読み (カタカナ) をひらがなにし、残った英単語と記号を読みに置き換える。"""
    return read_symbols(read_english(kata2hira(reading)))


def build_dataset(tokenizer, n_samples: int) -> DatasetDict:
    # 全件ダウンロードしてからシャッフルする (streaming のバッファ内シャッフルより偏りがない)
    full = load_dataset(DATASET, split="train")
    # 除外される分 (読みに英数字や記号が残る例が約25%、長すぎる例) の余裕を持たせた候補
    n_need = N_EVAL + n_samples
    pool = full.shuffle(seed=42).select(range(min(len(full), n_need * 2)))

    def to_pair(batch):
        prompts = [prompt(t) for t in batch["output"]]
        raw = [kata2hira(t) for t in batch["input"]]
        readings = [complete_reading(t) for t in batch["input"]]
        completions = [r + tokenizer.eos_token for r in readings]
        # SFTTrainer と同じく prompt + completion を連結してトークン数を数える
        ids = tokenizer([p + c for p, c in zip(prompts, completions, strict=True)])[
            "input_ids"
        ]
        return {
            "prompt": prompts,
            "completion": completions,
            "hiragana_only": [is_hiragana_only(r) for r in readings],
            # 英単語・記号の置き換えで、ひらがなだけの読みになった例
            "completed": [not is_hiragana_only(r) for r in raw],
            "n_tokens": [len(x) for x in ids],
        }

    pool = pool.map(to_pair, batched=True, remove_columns=pool.column_names)
    hira = pool.filter(lambda ok: ok, input_columns="hiragana_only")
    # max_length を超える例は末尾 (EOS) が切られて学習されるので、切り捨てずに除外する
    kept = hira.filter(lambda n: n <= MAX_LENGTH, input_columns="n_tokens")
    n_completed = sum(hira["completed"])
    print(f"英単語・記号を読みに置き換えた例: {n_completed} / {len(hira)} 件")
    print(f"英数字・記号などが残る読みで除外: {len(pool) - len(hira)} / {len(pool)} 件")
    print(f"長さ除外: {len(hira) - len(kept)} / {len(hira)} 件")
    assert len(kept) >= n_need, f"候補が足りない: {len(kept)} < {n_need}"
    kept = kept.remove_columns(["hiragana_only", "completed", "n_tokens"])

    # 先頭を評価に使う。除外はどれも例ごとに決まるので、n_samples が違っても評価セットは同じになる
    test = kept.select(range(N_EVAL))
    # 同じ文が重複して入っていることがあるので、評価と同じ入力文は学習から外す
    test_prompts = set(test["prompt"])
    rest = kept.select(range(N_EVAL, len(kept))).filter(
        lambda p: p not in test_prompts, input_columns="prompt"
    )
    assert len(rest) >= n_samples, f"候補が足りない: {len(rest)} < {n_samples}"
    train: Dataset = rest.select(range(n_samples))

    splits = DatasetDict(train=train, test=test)
    assert len(splits["test"]) == N_EVAL
    assert len(splits["train"]) == n_samples
    assert not test_prompts & set(splits["train"]["prompt"])
    for name in ("train", "test"):
        row = splits[name][0]
        assert row["prompt"].startswith(PROMPT_HEAD) and row["prompt"].endswith(
            PROMPT_TAIL
        )
        assert row["completion"].endswith(tokenizer.eos_token)
        assert is_hiragana_only(row["completion"].removesuffix(tokenizer.eos_token))
    return splits


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument(
        "--n-samples",
        type=int,
        required=True,
        help="学習に使う件数 (評価用は別に N_EVAL 件)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="出力先の最新のチェックポイントから学習を再開する (metrics.jsonl は追記)",
    )
    args = parser.parse_args()
    out_dir = Path(output_dir(args.n_samples))

    model, tokenizer = FastLanguageModel.from_pretrained(
        MODEL, max_seq_length=MAX_LENGTH, load_in_4bit=False
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=16,
        lora_alpha=16,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        use_gradient_checkpointing="unsloth",
        random_state=42,
    )

    splits = build_dataset(tokenizer, args.n_samples)
    # 検証用データは後の CER 評価 (evaluate.py) で使い回すので保存しておく
    out_dir.mkdir(parents=True, exist_ok=True)
    splits["test"].to_json(str(out_dir / "eval.jsonl"), force_ascii=False)

    metrics_path = out_dir / "metrics.jsonl"
    if not args.resume:
        metrics_path.write_text("", encoding="utf-8")  # 再実行時に前回分を引きずらない
    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=splits["train"],
        eval_dataset=splits["test"],
        callbacks=[MetricsLogger(str(metrics_path))],
        args=SFTConfig(
            output_dir=str(out_dir),
            max_length=MAX_LENGTH,
            packing=PACKING,
            per_device_train_batch_size=16,
            per_device_eval_batch_size=16,
            gradient_accumulation_steps=2,
            num_train_epochs=1,
            learning_rate=2e-4,
            lr_scheduler_type="cosine",
            warmup_ratio=0.03,
            bf16=True,
            logging_strategy="steps",
            logging_steps=LOGGING_STEPS,
            logging_first_step=True,
            eval_strategy="steps",
            eval_steps=EVAL_STEPS,
            save_steps=500,
            save_total_limit=2,
            report_to="none",
            seed=42,
        ),
    )
    trainer.train(resume_from_checkpoint=True if args.resume else None)
    model.save_pretrained(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))

    FastLanguageModel.for_inference(model)
    for text in [
        "高校までクラシックバレエを15年間習い、",
        "今日は良い天気ですね。",
        "We look forward to having you join us!",
        "詳しくは https://example.com/ をご覧ください。",
    ]:
        ids = tokenizer(prompt(text), return_tensors="pt").to(model.device)
        out = model.generate(**ids, max_new_tokens=128, do_sample=False)
        print(
            text,
            "->",
            tokenizer.decode(
                out[0][ids.input_ids.shape[1] :], skip_special_tokens=True
            ),
        )


assert complete_reading("We ルック having") == "うぃー るっく はーびんぐ"
assert complete_reading("ガラス/タイネツ") == "がらすすらっしゅたいねつ"
assert (
    complete_reading("ジュウイチ/4") == "じゅういちすらっしゅ4"
)  # 数字は残る (除外される)
assert output_dir(100_000) == "outputs/yomi-qwen3-4b-lora-hira-100k"
assert output_dir(300_000) == "outputs/yomi-qwen3-4b-lora-hira-300k"

if __name__ == "__main__":
    main()
