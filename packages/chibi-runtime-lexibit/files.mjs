// Pinned model and lexicon artifacts from https://huggingface.co/sizumita/lexibit-yomi.
// The WebAssembly runtime and JS bridge are bundled in ./runtime/ so no fetched code is ever evaluated.
export default {
  repository: "sizumita/lexibit-yomi",
  revision: "914dcb443df73823dca5252a6bb9c82f0a2f37f8",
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
    size: 440838,
    sha256: "1641a5ea50d7c860fc66cf04c568c483ccc2636fc7d353f13baa5b0071d4fd8f",
  },
};
