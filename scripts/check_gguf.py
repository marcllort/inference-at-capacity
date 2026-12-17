"""Check the GGUF weight adapter without allocating GPU memory or loading weights."""

import importlib.metadata
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import gguf
from vllm_gguf_plugin.weights_adapter.default import GGUFWeightsAdapter
from transformers import PretrainedConfig


def test(path):
    gguf_arch = gguf.GGUFReader(path).fields["general.architecture"].contents()
    out = {
        pkg: importlib.metadata.version(pkg)
        for pkg in ["gguf", "vllm", "vllm-gguf-plugin", "transformers"]
    }
    out["gguf_architecture"] = gguf_arch
    out["candidates"] = {}
    for identifier in dict.fromkeys([gguf_arch, "qwen4_exp", "qwen4_moe"]):
        conf = PretrainedConfig()
        conf.model_type = identifier
        conf.num_hidden_layers = 40
        try:
            GGUFWeightsAdapter(conf).build_name_map(SimpleNamespace(hf_config=conf))
        except RuntimeError as err:
            if "Unknown gguf model_type" not in str(err):
                raise
            out["candidates"][identifier] = str(err)
        else:
            out["candidates"][identifier] = "mapping found, loading untested"
    return out


if __name__ == "__main__":
    print(json.dumps(test(Path(sys.argv[1])), indent=2))
