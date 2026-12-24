import assert from "node:assert/strict";
import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

import { layer1 } from "chibi-runtime/tts";
import { files, loadLexiBit } from "../index.mjs";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const pkgRoot = path.resolve(__dirname, "..");
const repoRoot = path.resolve(__dirname, "../../..");

const dictPath = path.join(repoRoot, "build/web/dictionary.lyx");
const stdModelPath = path.join(repoRoot, "build/remote/v11-full/best.lbq");
const fastModelPath = path.join(repoRoot, "build/web-fast/model.lbq");
const ttsModelPath = path.join(repoRoot, ".local/chibi/chibi-tts-int4.gguf");

const hasLocalStd = fs.existsSync(dictPath) && fs.existsSync(stdModelPath);
const hasLocalTts = fs.existsSync(dictPath) && fs.existsSync(fastModelPath) && fs.existsSync(ttsModelPath);

async function loadStandardReader() {
  if (hasLocalStd) {
    return loadLexiBit({
      variant: "standard",
      dictionary: fs.readFileSync(dictPath),
      model: fs.readFileSync(stdModelPath),
    });
  }
  // In CI or standalone installs, fetch the pinned standard model from Hugging Face.
  return loadLexiBit({ variant: "standard", cache: false });
}

test("bundled lexibit.wasm matches files.mjs metadata", () => {
  const wasmBytes = fs.readFileSync(path.join(pkgRoot, "runtime", files.wasm.file));
  assert.equal(wasmBytes.byteLength, files.wasm.size);
  const sha256 = crypto.createHash("sha256").update(wasmBytes).digest("hex");
  assert.equal(sha256, files.wasm.sha256);
});

test("loadLexiBit produces accurate readings, handles OOV/variants/emoji, and matches layer1", async () => {
  const reader = await loadStandardReader();

  // Core readings & contextual disambiguation
  assert.equal(reader.read("ケーキの1/4を食べた。").reading, "ケーキノヨンブンノイチオタベタ");
  assert.equal(reader.read("会議は1/4に開催。").reading, "カイギワイチガツヨッカニカイサイ");
  assert.equal(
    reader.read("黄金郷の宝物館で北西端の値を見る。").reading,
    "オウゴンキョウノホウモツカンデホクセイタンノアタイオミル",
  );

  // Iteration marks (々), JIS/Ext-B variants (凜, 𠮷, 﨑, 𠮟), Latin diacritics, and emoji
  assert.equal(reader.read("水々しい").reading, "ミズミズシイ");
  assert.equal(reader.read("凜々しい").reading, "リリシイ");
  assert.equal(reader.read("𠮷野家").reading, "ヨシノヤ");
  assert.equal(reader.reading("𠮷野家"), reader.reading("吉野家"));
  assert.equal(reader.read("𠮟る").reading, "シカル");
  assert.equal(reader.read("嬉しい😀ね").reading, "ウレシイネ");
  assert.equal(reader.read("嬉しい👨‍👩‍👧‍👦ね").reading, "ウレシイネ");
  assert.equal(reader.read("caféに行く").reading, "カフェニイク");
  assert.ok(!reader.read("﨑山さん").reading.includes("フメイ"));
  assert.ok(!reader.read("안녕こんにちは").reading.includes("フメイ"));
  assert.ok(!reader.reading("嬉しい😀ね").includes("_"));

  // reading() encodes spoken long vowels with 「ー」 so layer1(reader.reading(s)) === read_layer1(s)
  const tokyoReading = reader.reading("東京に行こう");
  assert.equal(tokyoReading, "トーキョーニ/イコー");
  for (const s of [
    "東京に行こう",
    "思うように行こう",
    "話しています",
    "先生に聞く",
    "毛糸と手入れ",
    "最高峰が如意ヶ嶽である。",
    "とーやま校長が選んだ。",
    "一ヶ月と一ヵ所。",
    "水々しい",
    "凜々しい",
    "𠮷野家",
    "嬉しい😀ね",
    "100%達成！",
    "元気ですか？",
    "東京・大阪",
  ]) {
    const l1Direct = reader.read_layer1(s);
    const rd = reader.reading(s);
    assert.ok(!rd.includes("フメイ"), `unexpected フメイ in ${s}: ${rd}`);
    assert.equal(l1Direct.symbols[0], "<bos>", s);
    assert.equal(l1Direct.symbols.at(-1), "<eos>", s);
    assert.equal(l1Direct.symbols.length, l1Direct.pitch.length, s);
    assert.deepEqual(layer1(rd, { sentence: s }), l1Direct, `reading() vs read_layer1() mismatch on: ${s}`);
  }

  // Empty, punctuation-only, bare iteration marks, or emoji-only text returns empty Layer-1
  for (const s of ["", "   ", "・・・", "々", "ヽヾゝゞ", "😀🎉✨", "ーー"]) {
    assert.deepEqual(reader.read_layer1(s), { symbols: [], pitch: [] }, `expected empty Layer-1 for: ${JSON.stringify(s)}`);
    assert.equal(reader.reading(s), "", `expected empty reading() for: ${JSON.stringify(s)}`);
  }

  // Runtime user-dictionary patch & clearPatches
  await reader.patch("星詠社 ホシヨミシャ 3\n");
  assert.equal(reader.read("星詠社です。").reading, "ホシヨミシャデス");
  reader.clearPatches();
});

test("loadLexiBit works end-to-end as chibi-tts Speaker reader (local GGUF)", { skip: !hasLocalTts }, async () => {
  const { load } = await import("chibi-runtime/tts");
  const reader = await loadLexiBit({
    variant: "fast",
    dictionary: fs.readFileSync(dictPath),
    model: fs.readFileSync(fastModelPath),
  });
  const speaker = await load(fs.readFileSync(ttsModelPath), { reader });
  const { audio, sampleRate } = speaker.speak("東京に行こう。嬉しい😀ね！", { voice: "mio" });
  assert.equal(sampleRate, 24000);
  assert.ok(audio instanceof Float32Array);
  assert.ok(audio.length > sampleRate * 0.5);
});
