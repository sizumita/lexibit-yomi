import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

import { loadLexiBit } from "../index.mjs";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(__dirname, "../../..");

const dictPath = path.join(repoRoot, "build/web/dictionary.lyx");
const stdModelPath = path.join(repoRoot, "build/remote/v11-full/best.lbq");
const fastModelPath = path.join(repoRoot, "build/web-fast/model.lbq");

const hasLocalModels =
  fs.existsSync(dictPath) && fs.existsSync(stdModelPath) && fs.existsSync(fastModelPath);

test("loadLexiBit produces valid Layer-1 output and supports runtime patches", { skip: !hasLocalModels }, async () => {
  const reader = await loadLexiBit({
    variant: "standard",
    dictionary: fs.readFileSync(dictPath),
    model: fs.readFileSync(stdModelPath),
  });
  const cake = reader.read("ケーキの1/4を食べた。");
  assert.equal(cake.reading, "ケーキノヨンブンノイチオタベタ");

  const meeting = reader.read("会議は1/4に開催。");
  assert.equal(meeting.reading, "カイギワイチガツヨッカニカイサイ");

  const rare = reader.read("黄金郷の宝物館で北西端の値を見る。");
  assert.equal(rare.reading, "オウゴンキョウノホウモツカンデホクセイタンノアタイオミル");

  // Edge cases previously crashing layer1: ヶ/ヵ and phrase-initial ー
  for (const s of [
    "最高峰が如意ヶ嶽である。",
    "とーやま校長が選んだ。",
    "一ヶ月と一ヵ所。",
  ]) {
    const l1 = reader.read_layer1(s);
    assert.equal(l1.symbols[0], "<bos>");
    assert.equal(l1.symbols.at(-1), "<eos>");
    assert.equal(l1.symbols.length, l1.pitch.length);
    assert.ok(l1.symbols.length > 4);
  }

  // Empty / punctuation-only text returns empty Layer-1 (matching chibi-yomi contract)
  const empty = reader.read_layer1("・・・");
  assert.deepEqual(empty, { symbols: [], pitch: [] });

  // Runtime user-dictionary patch
  await reader.patch("星詠社 ホシヨミシャ 3\n");
  assert.equal(reader.read("星詠社です。").reading, "ホシヨミシャデス");
  reader.clearPatches();
});

test("loadLexiBit works end-to-end as chibi-tts Speaker reader", { skip: !hasLocalModels }, async () => {
  const ttsModelPath = path.join(repoRoot, ".local/chibi/chibi-tts-int4.gguf");
  if (!fs.existsSync(ttsModelPath)) return;

  const { load } = await import("chibi-runtime/tts");
  const reader = await loadLexiBit({
    variant: "fast",
    dictionary: fs.readFileSync(dictPath),
    model: fs.readFileSync(fastModelPath),
  });
  const speaker = await load(fs.readFileSync(ttsModelPath), { reader });
  const { audio, sampleRate } = speaker.speak("ケーキの1/4を食べた。", { voice: "mio" });
  assert.equal(sampleRate, 24000);
  assert.ok(audio instanceof Float32Array);
  assert.ok(audio.length > sampleRate * 0.5);
});
