from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Iterator

try:
    import torch
    import yaml
    from datasets import load_dataset
    from tokenizers import Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers
    from tokenizers.trainers import BpeTrainer
    from tqdm import tqdm
    from transformers import AutoTokenizer, PreTrainedTokenizerFast
except ImportError as importErr:
    print(f"missing dependency ({importErr.name}), run: uv sync", file=sys.stderr)
    raise SystemExit(1) from importErr

SPECIAL_TOKENS = [
    "<|endoftext|>",
    "<|im_start|>",
    "<|im_end|>",
]

SPECIAL_TOKEN_IDS = {
    "<|endoftext|>": 0,
    "<|im_start|>": 1,
    "<|im_end|>": 2,
}

# matches llama.cpp qwen2 split regex so gguf export tokenizes identically
QWEN2_SPLIT_REGEX = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    r"|[^\r\n\p{L}\p{N}]?\p{L}+"
    r"|\p{N}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)

CHATML_TEMPLATE = (
    "{% for message in messages %}"
    "{{'<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>' + '\n'}}"
    "{% endfor %}"
    "{% if add_generation_prompt %}"
    "{{ '<|im_start|>assistant\n' }}"
    "{% endif %}"
)

DEFAULT_CONFIG_PATH = Path("configs/model_100m.yaml")
DEFAULT_OUTPUT_DIR = Path("data/tokenizer")
DEFAULT_DATASET = "HuggingFaceFW/fineweb-edu"
DEFAULT_SUBSET = "sample-10BT"
DEFAULT_MAX_CHARS = 500_000_000
DEFAULT_DOC_CAP = 10_000
MIN_MERGE_FREQUENCY = 2
UINT16_MAX_VOCAB = 65_535
ROUND_TRIP_SAMPLE = "Hello world! I'm testing 12345.\n\tdef f(x): return x**2 # caf\u00e9 \U0001f680"


def loadModelConfig(configPath: Path) -> tuple[int, int]:
    if not configPath.is_file():
        print(f"missing model config at {configPath}", file=sys.stderr)
        raise SystemExit(1)
    with configPath.open("r", encoding="utf-8") as configFile:
        modelConfig = yaml.safe_load(configFile)
    return int(modelConfig["vocab_size"]), int(modelConfig["max_position_embeddings"])


def capTextStream(
    rawTexts: Iterator[str],
    maxChars: int,
    docCap: int,
    progressLabel: str,
) -> Iterator[str]:
    charCount = 0
    with tqdm(total=maxChars, unit="char", desc=progressLabel) as progressBar:
        for rawText in rawTexts:
            if not rawText:
                continue
            remaining = maxChars - charCount
            if remaining <= 0:
                return
            docText = rawText[:docCap][:remaining]
            charCount += len(docText)
            progressBar.update(len(docText))
            yield docText
            if charCount >= maxChars:
                return


def streamFinewebDocs(datasetName: str, subsetName: str) -> Iterator[str]:
    datasetStream = load_dataset(datasetName, name=subsetName, split="train", streaming=True)
    for row in datasetStream:
        yield row["text"]


def readLocalLines(inputPath: Path, docCap: int) -> Iterator[str]:
    if not inputPath.is_file():
        print(f"missing input file at {inputPath}", file=sys.stderr)
        raise SystemExit(1)
    with inputPath.open("r", encoding="utf-8") as inputFile:
        for lineText in inputFile:
            for offset in range(0, len(lineText), docCap):
                yield lineText[offset : offset + docCap]


def trainBpeTokenizer(textStream: Iterator[str], vocabSize: int) -> Tokenizer:
    tokenizer = Tokenizer(models.BPE(byte_fallback=False))
    tokenizer.normalizer = normalizers.NFC()

    # keep use_regex=False here, otherwise ByteLevel runs gpt2's regex on top of qwen2 and breaks llama.cpp parity
    tokenizer.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(QWEN2_SPLIT_REGEX), behavior="isolated", invert=False),
            pre_tokenizers.ByteLevel(add_prefix_space=False, trim_offsets=False, use_regex=False),
        ]
    )
    tokenizer.decoder = decoders.ByteLevel(add_prefix_space=False, trim_offsets=False, use_regex=False)
    tokenizer.post_processor = None

    trainer = BpeTrainer(
        vocab_size=vocabSize,
        min_frequency=MIN_MERGE_FREQUENCY,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tokenizer.train_from_iterator(textStream, trainer=trainer)
    return tokenizer


def saveFastTokenizer(
    rawTokenizer: Tokenizer,
    outputDir: Path,
    maxSeqLen: int,
) -> PreTrainedTokenizerFast:
    outputDir.mkdir(parents=True, exist_ok=True)
    fastTokenizer = PreTrainedTokenizerFast(
        tokenizer_object=rawTokenizer,
        bos_token="<|endoftext|>",
        eos_token="<|endoftext|>",
        pad_token="<|endoftext|>",
        unk_token=None,
        additional_special_tokens=["<|im_start|>", "<|im_end|>"],
        clean_up_tokenization_spaces=False,
        model_max_length=maxSeqLen,
        chat_template=CHATML_TEMPLATE,
    )
    fastTokenizer.save_pretrained(str(outputDir))
    return fastTokenizer


def saveTokenBytes(fastTokenizer: PreTrainedTokenizerFast, outputDir: Path) -> Path:
    vocabSize = len(fastTokenizer)
    idToToken = {tokenId: tokenText for tokenText, tokenId in fastTokenizer.get_vocab().items()}
    specialIds = set(fastTokenizer.all_special_ids)
    byteAlphabet = set(pre_tokenizers.ByteLevel.alphabet())

    # cant use decode() here since partial utf-8 byte tokens turn into 3-byte U+FFFD, so just count ByteLevel chars (1 char = 1 raw byte)
    tokenBytes = []
    for tokenId in range(vocabSize):
        if tokenId in specialIds:
            tokenBytes.append(0)
            continue
        tokenText = idToToken[tokenId]
        assert all(symbol in byteAlphabet for symbol in tokenText), (
            f"non-ByteLevel char in token id {tokenId}: {tokenText!r}"
        )
        tokenBytes.append(len(tokenText))

    byteTensor = torch.tensor(tokenBytes, dtype=torch.int32, device="cpu")
    outPath = outputDir / "token_bytes.pt"
    tmpPath = outputDir / "token_bytes.pt.tmp"
    with tmpPath.open("wb") as tmpFile:
        torch.save(byteTensor, tmpFile)
    os.replace(tmpPath, outPath)
    return outPath


def verifyTokenBytes(outputDir: Path, expectedSize: int) -> None:
    tokenBytesPath = outputDir / "token_bytes.pt"
    assert tokenBytesPath.is_file(), f"missing {tokenBytesPath}"
    tokenBytes = torch.load(tokenBytesPath, map_location="cpu", weights_only=True)
    assert tokenBytes.dtype == torch.int32, f"unexpected dtype: {tokenBytes.dtype}"
    assert tokenBytes.shape == (expectedSize,), f"unexpected shape: {tokenBytes.shape}"
    assert torch.all(tokenBytes[: len(SPECIAL_TOKENS)] == 0), "special tokens must have 0 byte length"
    assert torch.all(tokenBytes[len(SPECIAL_TOKENS) :] > 0), "normal tokens must have positive byte length"


def verifyTokenizer(
    outputDir: Path,
    expectedVocabSize: int,
    allowSmallerVocab: bool = False,
) -> None:
    fastTokenizer = AutoTokenizer.from_pretrained(str(outputDir))
    actualSize = len(fastTokenizer)

    if allowSmallerVocab:
        assert actualSize <= expectedVocabSize, f"vocab size {actualSize} exceeds target {expectedVocabSize}"
    else:
        assert actualSize == expectedVocabSize, f"vocab size mismatch: expected {expectedVocabSize}, got {actualSize}"
    assert actualSize <= UINT16_MAX_VOCAB, f"vocab size {actualSize} overflows uint16 shards"

    for tokenText, expectedId in SPECIAL_TOKEN_IDS.items():
        encodedIds = fastTokenizer.encode(tokenText, add_special_tokens=False)
        assert encodedIds == [expectedId], f"{tokenText} encoded to {encodedIds}, expected [{expectedId}]"
        assert expectedId in fastTokenizer.all_special_ids, f"{tokenText} missing from all_special_ids"

    encodedSample = fastTokenizer.encode(ROUND_TRIP_SAMPLE, add_special_tokens=False)
    decodedSample = fastTokenizer.decode(encodedSample)
    assert decodedSample == ROUND_TRIP_SAMPLE, f"round-trip mismatch: {decodedSample!r} != {ROUND_TRIP_SAMPLE!r}"

    renderedChat = fastTokenizer.apply_chat_template(
        [{"role": "user", "content": "hi"}],
        tokenize=False,
        add_generation_prompt=True,
    )
    expectedChat = "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n"
    assert renderedChat == expectedChat, f"unexpected ChatML rendering: {renderedChat!r}"
    renderedIds = fastTokenizer.encode(renderedChat, add_special_tokens=False)
    assert (
        renderedIds[0] == SPECIAL_TOKEN_IDS["<|im_start|>"]
        and SPECIAL_TOKEN_IDS["<|im_end|>"] in renderedIds
    ), "ChatML delimiters did not encode as single special ids"

    verifyTokenBytes(outputDir, actualSize)


def parseArgs() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="train and save the chatml bpe tokenizer")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--output-dir", dest="outputDir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--vocab-size", dest="vocabSize", type=int, default=None)
    parser.add_argument("--dataset", type=str, default=DEFAULT_DATASET)
    parser.add_argument("--subset", type=str, default=DEFAULT_SUBSET)
    parser.add_argument("--input-file", dest="inputFile", type=Path, default=None)
    parser.add_argument("--max-chars", dest="maxChars", type=int, default=DEFAULT_MAX_CHARS)
    parser.add_argument("--doc-cap", dest="docCap", type=int, default=DEFAULT_DOC_CAP)
    parser.add_argument("--allow-smaller-vocab", dest="allowSmallerVocab", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parseArgs()
    cfgVocabSize, maxSeqLen = loadModelConfig(args.config)
    vocabSize = args.vocabSize if args.vocabSize is not None else cfgVocabSize

    if args.inputFile is not None:
        rawStream = readLocalLines(args.inputFile, args.docCap)
        progressLabel = "Reading local file"
    else:
        rawStream = streamFinewebDocs(args.dataset, args.subset)
        progressLabel = "Streaming corpus"

    textStream = capTextStream(rawStream, args.maxChars, args.docCap, progressLabel)
    rawTokenizer = trainBpeTokenizer(textStream, vocabSize)
    fastTokenizer = saveFastTokenizer(rawTokenizer, args.outputDir, maxSeqLen)
    tokenBytesPath = saveTokenBytes(fastTokenizer, args.outputDir)
    verifyTokenizer(args.outputDir, vocabSize, allowSmallerVocab=args.allowSmallerVocab)

    print(f"Tokenizer saved to {args.outputDir} (vocab_size={len(fastTokenizer):,})")
    print(f"Token bytes saved to {tokenBytesPath}")
    print("Verification passed: special tokens, round-trip UTF-8, ChatML template, token_bytes.pt")


if __name__ == "__main__":
    main()
