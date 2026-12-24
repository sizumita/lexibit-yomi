// Pinned model and lexicon artifacts from https://huggingface.co/sizumita/lexibit-yomi.
// The WebAssembly runtime and JS bridge are bundled in ./runtime/ so no fetched code is ever evaluated.
export default {
  repository: "sizumita/lexibit-yomi",
  revision: "21856e37403f9c4325a3581fa02d00a7a314f7c4",
  dictionary: {
    file: "dictionary.lyx",
    size: 1303632,
    sha256: "968e86e304f2edef87adc0f652966123e8b8c186a2e820d03a4a62e1d84c3227",
  },
  models: {
    standard: {
      file: "lexibit-runtime/lexibit-yomi-standard.lbq",
      size: 1397404,
      sha256: "c54e65bdde37b5b2a77fb59edcc6d6e4f55dc70513617a3023a87587eec7cd03",
    },
    fast: {
      file: "lexibit-runtime/lexibit-yomi-fast.lbq",
      size: 588924,
      sha256: "6f755dcf7c20ee4a674632017768622367197e97b6ed7b059c2098da49531fd7",
    },
  },
  wasm: {
    file: "lexibit.wasm",
    size: 374234,
    sha256: "a1912aefec38ae7822454eeffd4a6097d31262a52d5608077f32e5e082a8432e",
  },
};
