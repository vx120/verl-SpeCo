# SPDX-License-Identifier: Apache-2.0
"""Opt-in TP=1, eager, single-request prefill snapshot worker extension."""

import torch


class LinearSpecWorkerExtension:
    def linearspec_arm(self, length):
        from vllm.distributed import get_tensor_model_parallel_world_size

        if get_tensor_model_parallel_world_size() != 1:
            raise ValueError("LinearSpec export requires TP=1")
        if getattr(self, "_ls_hooks", None):
            raise RuntimeError("Previous snapshot has not been collected")
        model = self.model_runner.get_model()
        candidates = [m for m in model.modules() if type(m).__name__ == "Qwen3_5Model"]
        if len(candidates) != 1:
            raise ValueError("Expected one dense Qwen3.5 text backbone")
        backbone = candidates[0]
        layers = backbone.layers
        start = len(layers) - 4
        previous = max(i for i in range(start) if hasattr(layers[i], "self_attn"))
        self._ls_data = {}
        self._ls_hooks = []
        data = self._ls_data

        def save(name, value):
            if name in data:
                raise RuntimeError("Export requires one unchunked prefill, no decode")
            if value.shape[0] != length:
                raise ValueError(f"Unexpected prefill length for {name}: {value.shape}")
            data[name] = value.detach().clone().cpu()

        def entry(module, args, kwargs):
            hidden = kwargs.get("hidden_states", args[0] if args else None)
            residual = kwargs.get("residual", args[1] if len(args) > 1 else None)
            save("entry_hidden", hidden if residual is None else hidden + residual)

        self._ls_hooks.append(
            layers[start].register_forward_pre_hook(entry, with_kwargs=True)
        )
        self._ls_hooks.append(
            backbone.norm.register_forward_hook(
                lambda m, a, out: save(
                    "last_hidden", out[0] if isinstance(out, tuple) else out
                )
            )
        )
        for i in (previous, start + 3):
            attn = layers[i].self_attn
            # Use the unfused norm/RoPE path so the actual pre-RoPE K is visible.
            attn.use_fused_qk_norm_rope_gate = False
            self._ls_hooks.append(
                attn.k_norm.register_forward_hook(
                    lambda m, a, out, i=i: save(f"entry_k_{i}", out.flatten(1))
                )
            )
            self._ls_hooks.append(
                attn.qkv_proj.register_forward_hook(
                    lambda m, a, out, i=i, attn=attn: save(
                        f"entry_v_{i}", out[0][:, -attn.kv_size :]
                    )
                )
            )
            if i == start + 3:

                def capture_kv(module, args, kwargs):
                    key = kwargs.get("key", args[1] if len(args) > 1 else None)
                    value = kwargs.get("value", args[2] if len(args) > 2 else None)
                    save("keys", key)
                    save("values", value)

                self._ls_hooks.append(
                    attn.attn.register_forward_pre_hook(capture_kv, with_kwargs=True)
                )
        for i in range(start, start + 3):
            layer = layers[i].linear_attn
            channels = 2 * layer.key_dim + layer.value_dim
            self._ls_hooks.append(
                layer.in_proj_qkvz.register_forward_hook(
                    lambda m, a, out, i=i, channels=channels: save(
                        f"conv_input_{i}", out[0][:, :channels]
                    )
                )
            )

            def state_hook(module, args, out, i=i):
                from vllm.forward_context import get_forward_context

                metadata = get_forward_context().attn_metadata[module.prefix]
                if metadata.num_prefills != 1 or metadata.num_decodes != 0:
                    raise RuntimeError("Expected a single prefill request")
                indices = metadata.prefill_state_indices
                if indices is None or indices.numel() != 1:
                    raise RuntimeError("Missing unique prefill state index")
                # vLLM stores [H,V,K]; HF/LinearSpec expects [H,K,V].
                state = module.kv_cache[1][indices[0]].transpose(-1, -2)
                data[f"recurrent_{i}"] = state.detach().float().clone().cpu()

            self._ls_hooks.append(layer.register_forward_hook(state_hook))
        return dict(start=start, previous=previous)

    def linearspec_collect(self, path):
        for hook in self._ls_hooks:
            hook.remove()
        self._ls_hooks = []
        data, self._ls_data = self._ls_data, {}
        torch.save(data, path)
        return {name: list(value.shape) for name, value in data.items()}
