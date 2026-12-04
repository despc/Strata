# Strata on the despc inference host

This profile loads Qwen3.8-Flash-Next v3.1 UD-Q4_K_XL with the Q4_0 MTP draft and a 262,144-token context. It splits the 48 layers across two V100s, an RTX 5070 Ti and an RTX 5080. The output head runs on the RTX 5080. The server listens on port 8080 on all IPv4 interfaces.

The files use absolute paths from the inference host. Install the two files in `/mnt/data/strata` to use the launch command there. For another host, adjust the checkout, engine, weights, tokenizer, draft, vision and expert-profile paths before starting. The [dual-driver build instructions](../../docs/OLDER_GPUS.md#separate-nvidia-driver-stacks-on-linux) describe the CUDA preload and GPU order.

```sh
/mnt/data/strata/start-q4-main.sh
```

The CUDA environment in the config carries the mixed-GPU decode tuning, the alternate attention kernel and the long-context selection path starting at 180,000 tokens.
